# NN-kNN math and technical audit

Discussion notes from December 3, 2026. See the [NN-kNN mathematics and gradient audit](nnknn_math_gradient_audit_2026-12-03.md) for the full findings and verification.

> **Caveat on the ablation results below (added December 9, 2026).** A method review found that the "Ablation result" blocks do not give the audited choices a fair test, so their conclusions are provisional until phase 3 of the same study finishes.
>
> - Every variant ran at settings selected for the control (temperature, learning rate, representation, mask size); the control is the winner of a 32-candidate grid.
> - The softplus mean-one glocal form fixes the distance scale, so it depends on the temperature more than the LeakyReLU form, and it ran at the control's temperature.
> - The 300-epoch budget stopped the glocal-fix arms and the full combination at the cap on 28 to 31 of 87 units, against 13 of 87 for the control.
> - The coefficient grids exclude 0 and do not bracket the optimum, and the full combination reused coefficients selected in another setting.
> - The pooled headline hides opposite signs: the full combination is better on classification (GMR 0.912) and worse on regression (GMR 1.104).
> - The log-space class loss is untestable on these tasks, because it differs from the floored loss only when the true-class mass is below 1e-6, which no recorded unit shows. "Tied" there does not mean "no effect".
> - Softmax and no pre-top-k mask are the audited choices and the control already has them; the Entmax15 and mask arms are reverse arms, and they ran with an unselected temperature and mask size.
>
> Phase 3 re-selects the temperature, mask size and coefficients per arm and adds a 600-epoch budget.

## Retrieval and attention

### Decisions

- Retire Entmax15 from the training workflow and use Softmax (`case_normalizer="softmax"`).
- Use every eligible case to compute attention and predictions in training, validation, and evaluation (`pre_topk_mask=False`).
- Use post-attention `top_k` selection for evaluation explanations and for the regression locality loss. For an explanation, select the `K` highest-attention eligible cases from the full attention vector that produced the prediction.

### Rationale

**Entmax15.** With scores `[0.25, 0.10, -0.20]`, increasing the middle score lowers the first case’s probability. Recomputing the shared cutoff after nudging the score gave a derivative of about `-0.543005`, which also follows from differentiating the constraint that the probabilities sum to one. Autograd gave about `-0.663943` because it held the bisection decisions fixed during backpropagation and missed how the cutoff moves with the middle score. The final normalization still contributed a gradient. [Entmax15 implementation](../model/nnknn_model.py#L476)

**Pre-top-k masking.** With `K=5`, a query whose highest-scoring correct-class case ranks sixth assigns zero probability mass to the correct class. Redistributing attention among the five selected cases leaves that mass at zero because they all have the wrong label. The loss stays near `18.42` from the `1e-8` probability floor, so the query gives retrieval zero task gradient while the selected set stays the same. With the mask off, the sixth case can contribute to the correct-class probability and the learning signal while it remains eligible. [Audit probe](nnknn_math_gradient_audit_2026-12-03.md#verification-and-implications-for-the-next-sweep)

### Ablation result (study audit_ablate_20261208_r760, exploratory)

The T1 path already used softmax with no pre-top-k mask (control ac); the study added reversal arms entx (Entmax15) and msk (pre-top-k mask, K=10) and leave-one-out arms all_m (mask added to the full combination) and all_tac (full combination at the temperature of ac).

| comparison (A vs B) | role | pipeline | scope | tasks | W/T/L (A better/tie/worse) | GMR (A/B) | Holm p |
|---|---|---|---|---|---|---|---|
| entx vs ac | reverse | ret | all | 29/29 | 5/1/23 | 1.157 | 0.007 |
| entx vs ac | reverse | rf | all | 29/29 | 9/1/19 | 1.063 | 0.186 |
| entx vs ac | reverse | ret | classification | 14/14 | 3/1/10 | 1.161 | 0.518 |
| entx vs ac | reverse | rf | classification | 14/14 | 5/1/8 | 1.097 | 0.836 |
| entx vs ac | reverse | ret | regression | 15/15 | 2/0/13 | 1.153 | 0.002 |
| entx vs ac | reverse | rf | regression | 15/15 | 4/0/11 | 1.032 | 0.077 |
| msk vs ac | reverse | ret | all | 29/29 | 5/3/21 | 1.167 | 0.010 |
| msk vs ac | reverse | rf | all | 29/29 | 14/1/14 | 1.112 | 0.554 |
| msk vs ac | reverse | ret | classification | 14/14 | 3/3/8 | 1.216 | 0.652 |
| msk vs ac | reverse | rf | classification | 14/14 | 6/1/7 | 1.259 | 0.836 |
| msk vs ac | reverse | ret | regression | 15/15 | 2/0/13 | 1.123 | 0.002 |
| msk vs ac | reverse | rf | regression | 15/15 | 8/0/7 | 0.990 | 0.804 |
| all_m vs all | leave-one-out from the full combination | ret | all | 29/29 | 9/1/19 | 1.053 | 0.738 |
| all_m vs all | leave-one-out from the full combination | rf | all | 29/29 | 14/2/13 | 1.050 | 1.000 |
| all_m vs all | leave-one-out from the full combination | ret | classification | 14/14 | 3/1/10 | 1.180 | 0.803 |
| all_m vs all | leave-one-out from the full combination | rf | classification | 14/14 | 4/2/8 | 1.138 | 0.519 |
| all_m vs all | leave-one-out from the full combination | ret | regression | 15/15 | 6/0/9 | 0.947 | 1.000 |
| all_m vs all | leave-one-out from the full combination | rf | regression | 15/15 | 10/0/5 | 0.974 | 0.416 |
| all_tac vs all | leave-one-out from the full combination | ret | all | 29/29 | 3/16/10 | 1.065 | 0.456 |
| all_tac vs all | leave-one-out from the full combination | rf | all | 29/29 | 3/17/9 | 1.026 | 0.356 |
| all_tac vs all | leave-one-out from the full combination | ret | classification | 14/14 | 2/6/6 | 1.181 | 0.372 |
| all_tac vs all | leave-one-out from the full combination | rf | classification | 14/14 | 0/7/7 | 1.066 | 0.072 |
| all_tac vs all | leave-one-out from the full combination | ret | regression | 15/15 | 1/10/4 | 0.967 | 1.000 |
| all_tac vs all | leave-one-out from the full combination | rf | regression | 15/15 | 3/10/2 | 0.990 | 1.000 |

Post-attention top-K was not trained on its own:

| check | evidence |
|---|---|
| post-attention top-K for explanations and the locality loss | unit test `tests/test_t1_audit_ablate_20261208.py::test_11_explanation_topk_never_returns_an_excluded_case`; a selection rule with no accuracy effect on its own, it enters training only through the locality arms (P6) |

Entmax15 concentrated attention on few cases: the per-unit median test effective neighbour count, averaged over each arm's 87 units, was 16.3322 under entx against 124.9407 under ac. The mask left a zero true-class mass share of 0.0109 under msk.

**Conclusion.** The evidence supports the audit decision to keep softmax and drop the pre-top-k mask in the retrieval-only pipeline: over all tasks, Entmax15 raised error (GMR 1.157, Holm p 0.007) and so did the K=10 mask (GMR 1.167, Holm p 0.010). Only the regression scope reaches Holm p < 0.05 on its own (Entmax15 GMR 1.153, mask GMR 1.123, Holm p 0.002 each). Classification has similar or larger GMRs (Entmax15 1.161, Holm p 0.518; mask 1.216, Holm p 0.652), but with 14 tasks the difference is not detectable; this does not mean the effect is smaller there. Once the pair-RF adapter is added, neither reversal shows a detectable difference (Entmax15 GMR 1.063, Holm p 0.186; mask GMR 1.112, Holm p 0.554), and adding the mask to the full combination also shows no detectable difference (GMR 1.053, Holm p 0.738 retrieval only). In the full combination, the point estimates favour the re-selected temperature: keeping the ac temperature gives GMR 1.065 (Holm p 0.456) retrieval only and GMR 1.026 (Holm p 0.356) with the RF, over all tasks. Neither difference is detectable. These results rest on 3 seeds, a single mask size (K=10) and no temperature re-selection inside the combination, and a non-significant result is not evidence of equivalence. Recommendation for the T1 default: keep softmax without a pre-top-k mask, adopt post-attention top-K for correctness, and keep the re-selected temperature. The temperature choice rests on the audit decision, not on these results.

Full tables: neural-cbr/results/t1/audit_ablate_20261208_r760/audit_points/P1-softmax-not-entmax15.md, P2-no-pre-topk-mask.md, P3-post-attention-topk.md, P11-temperature-recalibration.md

## Glocal feature weighting

**Decision (updated December 4, 2026).** Apply `torch.softmax(raw_mixing, dim=-1)` to the per-case mixing parameters (`glocal_weights`) across the shared patterns on each forward pass. Apply Softplus to the shared feature weights (`feature_weights`) and divide each pattern by its own mean across features. Combine these mean-one patterns using the case's mixing proportions. Positivity and mean one are the constraints on the shared patterns. [Current glocal weighting implementation](../model/nnknn_model.py#L129)

**Rationale.** Softmax makes the mixing coefficients positive proportions that sum to `1` for each case. Equal starting logits assign `1/S` to each of `S` shared patterns. With one pattern, its proportion is fixed at `1` and the mixing gradient is zero. Softplus keeps the contributions to squared distance nonnegative. Combining mean-one patterns with coefficients that sum to `1` gives each case's effective feature weights a mean of `1`. The training objective determines how that fixed total weight is distributed across features. [Distance and its derivatives](nnknn_math_gradient_audit_2026-12-03.md#distance-and-its-derivatives)

**Initialization.** When using multiple patterns and features, initialize the shared feature patterns independently so each starts with its own relative feature profile after mean-one normalization. Identical initial patterns with uniform case mixtures give zero gradients to the mixing parameters and identical gradients to the shared patterns.

### Ablation result (study audit_ablate_20261208_r760, exploratory)

Code change (T1 ablation path only; the shared core was not edited): arm acg replaces the control's LeakyReLU glocal weights with Softplus patterns divided by their mean, keeping the softmax mixing over the shared patterns that the control already has, so it reaches the full audited form W = softmax(G) @ (softplus(F) / mean softplus(F)) (P4a); arm gid keeps that weighting but starts all patterns identical, to test the independent initialisation (P4b, S > 1 tasks only).

| comparison (A vs B) | role | pipeline | scope | tasks | W/T/L (A better/tie/worse) | GMR (A/B) | Holm p |
|---|---|---|---|---|---|---|---|
| acg vs ac | add-one | ret | all | 29/29 | 11/2/16 | 1.096 | 0.108 |
| acg vs ac | add-one | rf | all | 29/29 | 11/4/14 | 0.996 | 0.697 |
| acg vs ac | add-one | ret | classification | 14/14 | 6/2/6 | 1.153 | 0.628 |
| acg vs ac | add-one | rf | classification | 14/14 | 6/4/4 | 0.976 | 0.859 |
| acg vs ac | add-one | ret | regression | 15/15 | 5/0/10 | 1.045 | 0.121 |
| acg vs ac | add-one | rf | regression | 15/15 | 5/0/10 | 1.016 | 0.378 |
| all_g vs all | leave-one-out from the full combination | ret | all | 29/29 | 12/4/13 | 1.017 | 0.810 |
| all_g vs all | leave-one-out from the full combination | rf | all | 29/29 | 14/5/10 | 0.992 | 1.000 |
| all_g vs all | leave-one-out from the full combination | ret | classification | 14/14 | 4/4/6 | 0.987 | 0.937 |
| all_g vs all | leave-one-out from the full combination | rf | classification | 14/14 | 4/5/5 | 1.003 | 1.000 |
| all_g vs all | leave-one-out from the full combination | ret | regression | 15/15 | 8/0/7 | 1.046 | 1.000 |
| all_g vs all | leave-one-out from the full combination | rf | regression | 15/15 | 10/0/5 | 0.982 | 0.482 |
| gid vs acg | reverse | ret | all | 21/21 | 11/0/10 | 1.001 | 0.919 |
| gid vs acg | reverse | rf | all | 21/21 | 4/3/14 | 1.002 | 0.396 |
| gid vs acg | reverse | ret | classification | 10/10 | 5/0/5 | 0.997 | 1.000 |
| gid vs acg | reverse | rf | classification | 10/10 | 3/3/4 | 0.994 | 1.000 |
| gid vs acg | reverse | ret | regression | 11/11 | 6/0/5 | 1.004 | 0.765 |
| gid vs acg | reverse | rf | regression | 11/11 | 1/0/10 | 1.008 | 0.084 |

Diagnostics (descriptive means over units, no test): with the audited weighting the negative-weight entry share is 0.0000 (acg) against 0.2001 (ac), and the collapsed top-1 share is lower but not zero, 0.0043 against 0.1053, with median test effective neighbours 102.3536 against 124.9407.

**Conclusion.** For the glocal weighting (P4a) the evidence shows no detectable difference in any pipeline or scope: the retrieval-only point estimate is worse with the audited form (acg vs ac, all tasks, GMR 1.096, 16 of 29 tasks worse, Holm p 0.108, not significant; the uncorrected p 0.027 does not count), and removing it from the full combination gives GMR 1.017 (Holm p 0.810). Once the pair-RF adapter is added, the add-one gap closes (GMR 0.996, Holm p 0.697) and the leave-one-out gap is GMR 0.992 (Holm p 1.000). For the independent initialisation (P4b), identical patterns show no detectable difference (GMR 1.001, Holm p 0.919 retrieval-only; GMR 1.002, Holm p 0.396 with the adapter), although with the adapter gid is worse in 10 of 11 regression tasks at a small size (GMR 1.008, Holm p 0.084, not significant), a direction that favours the audited independent initialisation. These are 3-seed exploratory results, our choice and not a PI decision; no detectable difference is not evidence of equivalence, and the temperature and coefficients were not re-selected for acg or inside the combination. Recommendation for the T1 default: no accuracy reason either way, adopt the audited weighting and independent initialisation for correctness (in the descriptive diagnostics acg has negative-weight entry share 0.0000 and collapsed top-1 share 0.0043, against 0.2001 and 0.1053 in ac), and watch the retrieval-only error ratio when the default pipeline is used without the adapter.

Full tables: neural-cbr/results/t1/audit_ablate_20261208_r760/audit_points/P4a-glocal-softmax-softplus-meanone.md, neural-cbr/results/t1/audit_ablate_20261208_r760/audit_points/P4b-independent-pattern-init.md

## Leave-one-out during training

**Decision.** Exclude a stored case if its stable ID matches the query's ID or its computed distance is below `1e-8`. Carry the original training row ID with each shuffled query. The published Table 1 benchmark uses its historical distance-only check. [Retrieval masks](../model/nnknn_model.py#L1128)

**Rationale.** The ID check blocks self-retrieval even when dropout gives the same row two different embeddings. The distance check also excludes distinct cases that are nearly identical in the learned representation. If all candidates meet either rule, the query has no eligible neighbors. [Leave-one-out audit](nnknn_math_gradient_audit_2026-12-03.md#training-feature-extraction-and-adaptation)

### Ablation result (study audit_ablate_20261208_r760, exploratory)

Code change in the T1 training path: the control (ac) already excluded the query's own stable ID. The audited arm (idd) also excludes any stored case whose learned distance is below `1e-8`. A third arm (dloo, distance-only, 10 MLP-representation tasks) drops the ID check.

| comparison (A vs B) | role | pipeline | scope | tasks | W/T/L (A better/tie/worse) | GMR (A/B) | Holm p |
|---|---|---|---|---|---|---|---|
| idd vs ac | add-one | ret | all | 29/29 | 9/10/10 | 1.040 | 0.601 |
| idd vs ac | add-one | ret | classification | 14/14 | 5/7/2 | 1.041 | 0.628 |
| idd vs ac | add-one | ret | regression | 15/15 | 4/3/8 | 1.038 | 0.142 |
| idd vs ac | add-one | rf | all | 29/29 | 8/11/10 | 0.991 | 0.948 |
| idd vs ac | add-one | rf | classification | 14/14 | 4/8/2 | 0.974 | 0.465 |
| idd vs ac | add-one | rf | regression | 15/15 | 4/3/8 | 1.008 | 0.547 |
| dloo vs idd | reverse | ret | all | 10/10 | 0/9/1 | 1.005 | descr. |
| dloo vs idd | reverse | ret | classification | 6/6 | 0/5/1 | 1.008 | descr. |
| dloo vs idd | reverse | ret | regression | 4/4 | 0/4/0 | 1.000 | descr. |
| dloo vs idd | reverse | rf | all | 10/10 | 0/10/0 | 1.000 | descr. |
| dloo vs idd | reverse | rf | classification | 6/6 | 0/6/0 | 1.000 | descr. |
| dloo vs idd | reverse | rf | regression | 4/4 | 0/4/0 | 1.000 | descr. |
| all_i vs all | leave-one-out from the full combination | ret | all | 29/29 | 8/18/3 | 0.995 | 0.456 |
| all_i vs all | leave-one-out from the full combination | ret | classification | 14/14 | 3/10/1 | 0.991 | 0.803 |
| all_i vs all | leave-one-out from the full combination | ret | regression | 15/15 | 5/8/2 | 0.999 | 0.947 |
| all_i vs all | leave-one-out from the full combination | rf | all | 29/29 | 7/20/2 | 0.999 | 0.304 |
| all_i vs all | leave-one-out from the full combination | rf | classification | 14/14 | 1/12/1 | 0.999 | 1.000 |
| all_i vs all | leave-one-out from the full combination | rf | regression | 15/15 | 6/8/1 | 0.998 | 0.168 |

The distance rule is active: idd excluded a mean of 6312.2759 near-duplicate cases per unit at the best epoch, and its collapsed top-1 share was 0.1915 against 0.1053 for ac.

**Conclusion.** The study detects no accuracy difference from adding the distance rule to ID-based leave-one-out. With retrieval only over all 29 tasks the GMR is 1.040 (Holm p 0.601), and in regression the arm lost more tasks than it won (4/3/8, GMR 1.038, Holm p 0.142). With the pair-RF adapter over all 29 tasks the add-one GMR is 0.991 (Holm p 0.948). Removing the rule from the full combination (all_i vs all; for this arm GMR > 1 would support the rule) gives GMR 0.999, Holm p 0.304 with rf over all 29 tasks, and GMR 0.995, Holm p 0.456 with retrieval only; both values are below 1. Every one of these is a no detectable difference result. None is evidence of equivalence. The rf regression leave-one-out row has an uncorrected p of 0.028, but after Holm correction it is 0.168 and is not significant. The distance-only comparison covers 10 MLP-representation tasks and is descriptive only. The study used 3 seeds, and coefficients and temperature were not re-selected inside the combination. Recommendation for the T1 default: the study found no detectable accuracy difference, which is not evidence of equivalence, and the retrieval-only regression row leans against idd (4/3/8, GMR 1.038, not significant). The choice is therefore made on design grounds (our choice, not a PI decision): we adopt the ID-or-distance rule, because it also excludes stored cases at learned distance below 1e-8 from the query, and the diagnostics show the rule is active (idd excluded a mean of 6312.2759 cases per unit at the best epoch). The data do not show an accuracy benefit from this, since ac already excludes the query's own ID. The published Table 1 path is not changed (project rule: Table 1 code path, outputs and numbers stay as published).

Full tables: neural-cbr/results/t1/audit_ablate_20261208_r760/audit_points/P5-loo-id-or-distance.md, neural-cbr/results/t1/audit_ablate_20261208_r760/ablation_matrix.md

## Regression locality loss

**Decision.** Compute the squared excess-distance penalty in target units for tracked regression experiments. Use the MAD-based `sigma_y` to set the tolerance `eps_sigma_multiplier * sigma_y`. In training and validation, select the `K` highest-attention cases from the full attention vector and renormalize their weights within that subset for the locality term. Square `max(0, abs(y_case - y_true) - tolerance)` for each selected case and take the weighted sum using those subset weights. [Current top-k selection](../model/nnknn_model.py#L1455), [current locality loss](../model/nnknn_model.py#L2285).

**Future directions.** Use squared excess distance as the sole locality term in the current core experiments. Defer KL (`lambda_kl`), coverage (`lambda_cover`), pairwise ranking (`lambda_pair`), entropy (`lambda_ent`), and signed balance (`lambda_balance`) to future research. Set their coefficients to `0` in the current core experiments.

**Locality schedule.** Set `locality_warmup_epochs=0` and `locality_ramp_epochs=0` for current core experiments. When locality is enabled, use a fixed `lambda_expdist` from the first epoch. Defer warm-up and ramp design to future work. When revisiting the ramp, resolve the `lambda_expdist` default consistently between the schedule and the loss to avoid a jump at full strength. [Current schedule](../model/nnknn_model.py#L1810).

**Rationale.** Dividing by `sigma_y` before squaring amplifies the penalty by `1 / sigma_y²`. When MAD is zero, the `1e-6` floor can make ordinary target gaps dominate MSE. In target units, equally weighted gaps of `1` and `2` give a penalty of about `2.5` at negligible tolerance, contributing about `0.25` at `lambda_expdist=0.1`. The squared locality penalty and MSE now scale together when targets are rescaled. [Locality scale audit](nnknn_math_gradient_audit_2026-12-03.md#training-feature-extraction-and-adaptation)

### Ablation result (study audit_ablate_20261208_r760, exploratory)

Code change: the T1 ablation path gained the audited locality loss for regression tasks, with post-attention top-K (arm `la`); the shared core files were not edited, and the post-attention top-K rule on its own is covered by `tests/test_t1_audit_ablate_20261208.py::test_11_explanation_topk_never_returns_an_excluded_case` (P3, no trained arm).

| comparison (A vs B) | role | pipeline | scope | tasks | W/T/L (A better/tie/worse) | GMR (A/B) | Holm p |
|---|---|---|---|---|---|---|---|
| la vs ac | add-one | ret | all | 15/15 | 4/0/11 | 1.008 | 0.124 |
| la vs ac | add-one | ret | regression | 15/15 | 4/0/11 | 1.008 | 0.124 |
| la vs ac | add-one | rf | all | 15/15 | 10/0/5 | 0.990 | 0.697 |
| la vs ac | add-one | rf | regression | 15/15 | 10/0/5 | 0.990 | 0.554 |
| all_c vs all | leave-one-out from the full combination | ret | all | 15/15 | 11/0/4 | 0.970 | 0.287 |
| all_c vs all | leave-one-out from the full combination | ret | regression | 15/15 | 11/0/4 | 0.970 | 0.287 |
| all_c vs all | leave-one-out from the full combination | rf | all | 15/15 | 6/0/9 | 1.008 | 1.000 |
| all_c vs all | leave-one-out from the full combination | rf | regression | 15/15 | 6/0/9 | 1.008 | 1.000 |
| ll vs la | form | ret | all | 3/3 | 2/0/1 | 1.111 | descr. |
| ll vs la | form | ret | regression | 3/3 | 2/0/1 | 1.111 | descr. |
| ll vs la | form | rf | all | 3/3 | 3/0/0 | 0.911 | descr. |
| ll vs la | form | rf | regression | 3/3 | 3/0/0 | 0.911 | descr. |

The loss does act on its target: the mean audited locality term is 0.4373 in `la` and 0.5502 in `all`, against 1.3522 in `all_c` where it is not trained (the `all` mean is over 87 units from all 29 tasks, the other two over 45 regression units, so 0.5502 is not like-for-like), but there is no detectable difference in prediction error.

**Conclusion.** The evidence neither supports nor contradicts the audit decision: adding the audited locality loss to the control shows no detectable difference on the 15 regression tasks, in retrieval only (GMR 1.008, Holm p 0.124, 4 better and 11 worse) and with the pair-RF adapter (GMR 0.990, Holm p 0.697 in scope all, 0.554 in scope regression). Inside the full combination, removing the locality term leaves retrieval-only error slightly lower (GMR 0.970, 11 of 15 tasks better without it, Holm p 0.287), which is still no detectable difference; with the pair-RF adapter the direction flips (GMR 1.008, 6/0/9, Holm p 1.000), no detectable difference. The legacy form against the audited form is descriptive only (3 flagged tasks): worse in retrieval (GMR 1.111) and better with the adapter (GMR 0.911), so the form comparison has no direction. The locality coefficient grid {0.01, 0.1, 1} put 7 of 15 tasks at the lower edge (0.01), 6 in the middle and 2 at the upper edge (1), so the optimum is not bracketed and smaller values may suit better; with 3 seeds, and no re-selection of the coefficient inside the combination, a small effect cannot be ruled out, and "no detectable difference" is not evidence of equivalence. Recommendation for the T1 default: no accuracy reason either way; when locality is enabled, adopt the audited target-unit form with post-attention top-K, as the audit asks; this rests on the audit's reasoning, not on an accuracy gain in this study.

Full tables: neural-cbr/results/t1/audit_ablate_20261208_r760/audit_points/P6-regression-locality-target-units.md, neural-cbr/results/t1/audit_ablate_20261208_r760/audit_points/P3-post-attention-topk.md

## Classification loss

**Decision.** Replace the probability-floored class-mass loss with negative log-likelihood computed in log space. For each query with an eligible correct-class case, compute `log_attention = log_softmax(eligible_scores / tau)` over every eligible case. The loss is `-logsumexp(log_attention[same_class])`. [Current class-mass loss](../model/nnknn_model.py#L1510)

**Rationale.** The loss still rewards the total vote for the correct class. Computing it from the scores preserves the gradient when that vote is tiny. In the audit's two-case example at temperature `1`, the correct case scored `40` points below the wrong case. The floored loss gave a correct-case score gradient of about `-4.25e-10`. The log-space loss gives about `-1`. [Loss and attention derivatives](nnknn_math_gradient_audit_2026-12-03.md#loss-and-attention-derivatives)

### Ablation result (study audit_ablate_20261208_r760, exploratory)

Code change: arm acl replaces the floored class-mass loss of the control ac with the log-space loss `-logsumexp(log_softmax(eligible_scores / tau)[same_class])`; nothing else changed. It was trained on the 14 classification tasks only.

| comparison (A vs B) | role | pipeline | scope | tasks | W/T/L (A better/tie/worse) | GMR (A/B) | Holm p |
|---|---|---|---|---|---|---|---|
| acl vs ac | add-one | ret | all | 14/14 | 0/14/0 | 1.000 | - (not computable) |
| acl vs ac | add-one | ret | classification | 14/14 | 0/14/0 | 1.000 | - (not computable) |

No regression scope exists for this arm (the loss applies to classification only). No rf row, no reverse row and no leave-one-out-from-the-full-combination row exist for this point.

Diagnostics: test NLL is 0.2993 for acl (42 units) and 0.2992 for ac (87 units), and acl ran 153.3095 epochs on average against 146.1379; the zero- and tiny-true-mass shares were not recorded ("-"), so the run does not show how often the tiny-vote regime that motivates the change occurred.

**Conclusion.** The evidence neither supports nor contradicts the audit decision on accuracy: on the retrieval-only pipeline every one of the 14 classification tasks tied (0/14/0), so there is no detectable difference. The GMR is 1.000 and no Holm p could be computed, because the Wilcoxon test has no non-zero differences. The study has no pair-RF comparison for this arm, so nothing can be said about the effect once the adapter is added. The study is exploratory with 3 seeds; ties on all tasks are not evidence of equivalence, and the run did not record how often the correct-class vote was tiny, which is the regime the audit names as the one where the floored loss loses its gradient. Recommendation for the T1 default: no accuracy reason either way; adopt the log-space loss for correctness, since it keeps a usable gradient (about -1 instead of about -4.25e-10 in the audit's two-case example, not measured in this study) when the correct-class vote is tiny.

Full tables: neural-cbr/results/t1/audit_ablate_20261208_r760/audit_points/P7-log-space-class-loss.md, neural-cbr/results/t1/audit_ablate_20261208_r760/ablation_matrix.md

## Case-bias penalty

**Decision.** For tracked NN-kNN training, replace the explicit case-bias L2 penalty with centered L2 across the active stored cases. With `biases` denoting the active bias vector, the loss term is `lambda_case_bias * ((biases - biases.mean()) ** 2).mean()`. Use the existing Adam weight-decay settings, which default to `1e-5` and apply to the case biases as well.

**Rationale.** Centered L2 shrinks differences between case biases. With `bias_minus_distance` and Softmax, both attention and the centered penalty are invariant to a common shift in all case biases. Adam's coupled weight decay still acts on the absolute bias values, so a common starting bias can affect the optimizer updates. [Current optimizer](../model/common/core.py#L180)

### Ablation result (study audit_ablate_20261208_r760, exploratory)

The T1 training path gained the centred case-bias penalty lambda mean((b - mean b)^2) (arm bc), and a plain penalty at the same coefficient (arm bp) for the form check; lambda was selected per task from {0.1, 1, 10} on dev seeds, and the shared core files were not edited.

| comparison (A vs B) | role | pipeline | scope | tasks | W/T/L (A better/tie/worse) | GMR (A/B) | Holm p |
|---|---|---|---|---|---|---|---|
| bc vs ac | add-one | ret | all | 29/29 | 15/4/10 | 0.956 | 0.484 |
| bc vs ac | add-one | ret | classification | 14/14 | 6/4/4 | 0.918 | 0.628 |
| bc vs ac | add-one | ret | regression | 15/15 | 9/0/6 | 0.993 | 0.561 |
| bc vs ac | add-one | rf | all | 29/29 | 15/3/11 | 0.961 | 0.697 |
| bc vs ac | add-one | rf | classification | 14/14 | 7/3/4 | 0.932 | 0.465 |
| bc vs ac | add-one | rf | regression | 15/15 | 8/0/7 | 0.988 | 0.679 |
| all_b vs all | leave-one-out from the full combination | ret | all | 15/15 | 10/0/5 | 0.955 | 0.456 |
| all_b vs all | leave-one-out from the full combination | ret | regression | 15/15 | 10/0/5 | 0.955 | 0.603 |
| all_b vs all | leave-one-out from the full combination | rf | all | 15/15 | 6/0/9 | 1.018 | 1.000 |
| all_b vs all | leave-one-out from the full combination | rf | regression | 15/15 | 6/0/9 | 1.018 | 1.000 |
| bp vs bc | form | ret | all | 29/29 | 14/7/8 | 1.005 | 0.976 |
| bp vs bc | form | ret | classification | 14/14 | 1/7/6 | 1.019 | 0.025 |
| bp vs bc | form | ret | regression | 15/15 | 13/0/2 | 0.992 | 0.012 |
| bp vs bc | form | rf | all | 29/29 | 16/7/6 | 0.997 | 0.108 |
| bp vs bc | form | rf | classification | 14/14 | 3/7/4 | 0.998 | 1.000 |
| bp vs bc | form | rf | regression | 15/15 | 13/0/2 | 0.996 | 0.026 |

Arms with the penalty show smaller case-bias spread relative to the temperature (mean bias_std_over_tau; the diagnostics give arm means only, so the task sets differ): bc 0.1205 and bp 0.1597 (87 units, all 29 tasks), all 0.2736 (87 units, all 29 tasks); all_b, the full combination without the penalty, 1.1721 (45 units, the 15 regression tasks only). On the same 45 regression units, all_c (full combination with the locality loss reverted, penalty kept) is 0.3203 and la (control plus locality loss, no penalty) is 0.7765. The bc/all versus all_b comparison is over different task sets and is only indicative; ac does not log this diagnostic.

**Conclusion.** Adding the centred penalty to the control shows no detectable difference in either pipeline or scope (retrieval, all tasks: GMR 0.956, Holm p 0.484; classification GMR 0.918, Holm p 0.628), although the point estimates lean in its favour. Removing it from the full combination also shows no detectable difference, and the two point estimates point in opposite directions: with retrieval only the version without the penalty is nominally better (GMR 0.955, Holm p 0.456, leaning against the penalty), with the pair-RF adapter nominally worse (GMR 1.018, Holm p 1.000, leaning for it); these rows cover the 15 regression tasks only. On the form, centring beats the plain penalty on classification with retrieval only (GMR 1.019, Holm p 0.025), while the plain penalty is slightly better on regression (retrieval GMR 0.992, Holm p 0.012; pair RF GMR 0.996, Holm p 0.026); both effects are under 2% and the classification comparison shows no detectable difference with the pair-RF adapter (GMR 0.998, Holm p 1.000). Caveats: 3 seeds, a 3-point lambda grid with 12/29 tasks at the lower edge and 8/29 at the upper edge, so the optimum is not bracketed, and lambda was not re-selected inside the combination. Recommendation for the T1 default: no detectable accuracy difference in the add-one and leave-one-out comparisons (not evidence of equivalence); adopt the centred form on the audit document's argument (section "Case-bias penalty", Rationale: with bias_minus_distance and Softmax, both the attention and the centred penalty are invariant to a common shift of all case biases), and note that the plain form was marginally better on regression.

Full tables: neural-cbr/results/t1/audit_ablate_20261208_r760/audit_points/P8-centred-case-bias-penalty.md

## Regression target shape

**Priority and confidence.** High priority and high confidence.

**Decision.** In the regression path of `train_model`, validate that the training and validation targets each supply one scalar per query. Convert column targets `[N, 1]` to flat targets `[N]` before constructing the data loaders and case labels. Use the flat targets in both training stages, validation loss, and validation metrics so each prediction is paired with its own target. [Training loss](../model/nnknn_model.py#L2065), [validation loss and metrics](../model/nnknn_model.py#L1866).

**Evidence and verification.** Predictions shaped `[B]` and targets shaped `[B, 1]` currently broadcast to `[B, B]`, so each prediction is trained against the whole batch. The CPU probe reproduced a loss of `8` and gradients of `[2, -2]` for predictions `[2, -2]` against matching column targets. The flat targets gave loss `0` and gradients `[0, 0]`. Verify that the two supported target shapes give the same one-to-one loss, gradients, and validation metrics. The standard regression workflow already supplies flat targets. [Workflow preprocessing](../model/regression_workflow.py#L518).

### Ablation result (study audit_ablate_20261208_r760, exploratory)

No code change was trained for this entry: the T1 path already flattens regression targets, checked by the unit test `tests/test_t1_audit_ablate_20261208.py::test_9_target_shape_flat_and_column_agree_two_columns_raise`.

| check | evidence |
|---|---|
| T1 target shape | T1 already flattens the targets (core.py:217/407, allcase_fix.py:239/313): a retrain would be identical |
| unit test | `tests/test_t1_audit_ablate_20261208.py::test_9_target_shape_flat_and_column_agree_two_columns_raise` (flat and column targets agree; two-column targets raise) |
| trained arm | none (no ablation row in ablation_matrix.md) |

**Conclusion.** The T1 path already follows the audit decision: every regression target is one scalar per query, flattened before training. No arm was trained, so there is no GMR or Holm p for this entry, and none is needed: a retrain with the fix would give the same model. The check rests on a unit test and code reading, not on an experiment; the shared core file model/nnknn_model.py, where this section's evidence locates the `[B]` against `[B, 1]` broadcast to `[B, B]` (`train_model` training and validation loss), was not edited because it is shared with the published Table 1 path. Recommendation for the T1 default: keep current behaviour, which already complies; the change this section's Decision asks for in `train_model` (model/nnknn_model.py) is still open for the shared path.

Full tables: neural-cbr/results/t1/audit_ablate_20261208_r760/audit_points/P9-regression-target-shape.md, neural-cbr/results/t1/audit_ablate_20261208_r760/ablation_matrix.md

## Adapter-only training mode

**Decision.** In every adapter-only phase of tracked sequential or alternating training, freeze the retrieval parameters and set the retrieval model, including its feature extractor, to evaluation mode. Train the adapter in training mode. For an attached adapter, put the retrieval model in eval mode first and then put the adapter itself in training mode. [Current supervised stage 2](../model/nnknn_model.py#L2134).

**Rationale.** Evaluation mode disables standard dropout and stops updates to BatchNorm running statistics in the feature extractor during adapter-only training. Freezing parameter gradients alone leaves those behaviors active in training mode.

**Training eligibility.** For training queries drawn from the case base, pass their stable IDs and the configured near-zero distance exclusion explicitly. The default distance exclusion depends on the retrieval model's training flag, so it must be passed explicitly when retrieval is in eval mode. [Current retrieval mask](../model/nnknn_model.py#L1129).

### Ablation result (study audit_ablate_20261208_r760, exploratory)

No trained arm for this entry. The evidence is the unit test `tests/test_t1_audit_ablate_20261208.py::test_10_projector_mode_free_at_dropout_zero_and_sync_adapter_phase_in_eval_mode`, and it covers the F pipeline (sync.py) only.

| check | evidence |
|---|---|
| Retrieval model in eval mode during the adapter-only phase | The F pipeline (sync.py) already runs the adapter phase in eval mode (unit test above). |
| Explicit eligibility (stable IDs, distance exclusion) | The F pipeline already passes explicit IDs in the adapter phase (unit test above). Distance exclusion is not covered by the recorded reason. |
| Dropout effect on the encoder | The encoder is deterministic at dropout 0 (unit test above). BatchNorm is not covered by the recorded evidence. |
| Retraining | Not done: retraining F would reproduce the recorded F. |

**Conclusion.** No ablation was run, so this entry has no GMR or Holm p, and no accuracy comparison between train-mode and eval-mode retrieval was made. The unit test checks that the adapter-only phase of the jointly trained pipeline F (sync.py) runs retrieval in eval mode with explicit IDs, and that the encoder projection is deterministic at dropout 0; so for the F pipeline the audit decision is followed for eval mode and explicit IDs, while distance exclusion and BatchNorm are not covered by this evidence. Per the study limits, the shared core files (model/nnknn_model.py, model/common/core.py) were not edited because they are shared with the published Table 1 path, so this check says nothing about code paths outside sync.py. Recommendation for the T1 default (exploratory, our choice, not a PI decision): keep the current F-pipeline behaviour; there is no measured accuracy reason either way, and the rule should be kept for correctness in any future configuration with dropout or BatchNorm.

Full tables: neural-cbr/results/t1/audit_ablate_20261208_r760/audit_points/P10-adapter-only-eval-mode-and-explicit-eligibility.md

## Combined ablation of all audited choices

### Ablation result (study audit_ablate_20261208_r760, exploratory)

Code: the T1 audit-ablation code adds an arm `all` that turns on every audited choice at once (Softmax with no pre-top-k mask, audited glocal weighting, ID-or-distance leave-one-out, log-space class loss, centred bias penalty, audited locality loss for regression) at the temperature of `acft`, plus six arms that each revert one choice; the shared core files (model/nnknn_model.py, model/common/core.py) were not edited.

Headline (all audited choices together):

| comparison (A vs B) | role | pipeline | scope | tasks | W/T/L (A better/tie/worse) | GMR (A/B) | Holm p |
|---|---|---|---|---|---|---|---|
| all vs ac | headline | ret | all | 29/29 | 13/3/13 | 1.006 | 1.000 |
| all vs acft | headline | ret | all | 29/29 | 13/3/13 | 0.983 | 1.000 |
| all vs ac | headline | rf | all | 29/29 | 16/3/10 | 0.990 | 0.877 |
| all vs acft | headline | rf | all | 29/29 | 13/3/13 | 1.017 | 0.877 |
| all vs ac | headline | ret | classification | 14/14 | 9/3/2 | 0.912 | 0.068 |
| all vs acft | headline | ret | classification | 14/14 | 7/3/4 | 0.900 | 0.248 |
| all vs ac | headline | rf | classification | 14/14 | 8/3/3 | 0.976 | 0.495 |
| all vs acft | headline | rf | classification | 14/14 | 5/3/6 | 1.058 | 0.790 |
| all vs ac | headline | ret | regression | 15/15 | 4/0/11 | 1.104 | 0.096 |
| all vs acft | headline | ret | regression | 15/15 | 6/0/9 | 1.067 | 0.454 |
| all vs ac | headline | rf | regression | 15/15 | 8/0/7 | 1.003 | 0.804 |
| all vs acft | headline | rf | regression | 15/15 | 8/0/7 | 0.981 | 0.505 |

Leave-one-out from the full combination (A = `all` with one choice reverted, B = `all`; GMR > 1 means reverting hurts, so the audited choice helps inside the combination):

| comparison (A vs B) | reverted choice | pipeline | scope | tasks | W/T/L (A better/tie/worse) | GMR (A/B) | Holm p |
|---|---|---|---|---|---|---|---|
| all_m vs all | P2: pre-top-k mask added | ret | all | 29 | 9/1/19 | 1.053 | 0.738 |
| all_m vs all | P2: pre-top-k mask added | rf | all | 29 | 14/2/13 | 1.050 | 1.000 |
| all_g vs all | P4a: glocal weighting | ret | all | 29 | 12/4/13 | 1.017 | 0.810 |
| all_g vs all | P4a: glocal weighting | rf | all | 29 | 14/5/10 | 0.992 | 1.000 |
| all_i vs all | P5: leave-one-out | ret | all | 29 | 8/18/3 | 0.995 | 0.456 |
| all_i vs all | P5: leave-one-out | rf | all | 29 | 7/20/2 | 0.999 | 0.304 |
| all_c vs all | P6: locality loss | ret | all (regression tasks only) | 15 | 11/0/4 | 0.970 | 0.287 |
| all_c vs all | P6: locality loss | rf | all (regression tasks only) | 15 | 6/0/9 | 1.008 | 1.000 |
| all_b vs all | P8: bias penalty | ret | all (15 tasks trained) | 15 | 10/0/5 | 0.955 | 0.456 |
| all_b vs all | P8: bias penalty | rf | all (15 tasks trained) | 15 | 6/0/9 | 1.018 | 1.000 |
| all_tac vs all | P11: temperature kept from ac | ret | all | 29 | 3/16/10 | 1.065 | 0.456 |
| all_tac vs all | P11: temperature kept from ac | rf | all | 29 | 3/17/9 | 1.026 | 0.356 |

Interactions (contrast of per-task log ratios: the effect of reverting a choice inside `all` minus its effect when added to `ac`; 29 tasks; Wilcoxon p, not corrected for the six tests):

| point | contrast | pipeline | mean | p |
|---|---|---|---|---|
| P4a | log(all_g/all) - log(ac/acg) | ret | 0.108 | 0.016 |
| P4a | log(all_g/all) - log(ac/acg) | rf | -0.012 | 0.970 |
| P5 | log(all_i/all) - log(ac/idd) | ret | 0.034 | 0.936 |
| P5 | log(all_i/all) - log(ac/idd) | rf | -0.010 | 0.647 |
| P2 | log(all_m/all) - log(msk/ac) | ret | -0.102 | 0.066 |
| P2 | log(all_m/all) - log(msk/ac) | rf | -0.057 | 0.274 |

Coefficient grids. The bias-penalty and locality coefficients were selected on dev seeds 20/21 from 3-point grids, and many tasks chose an edge: for the bias penalty (lambda in {0.1, 1, 10}) 12 of 29 tasks chose the lower edge (0.1) and 8 of 29 the upper edge (10); for the locality loss (lambda in {0.01, 0.1, 1}) 7 of 15 chose the lower edge (0.01) and 2 of 15 the upper edge (1). The optimum is therefore not bracketed for those tasks. Inside `all`, the coefficients and the temperature were taken from the single-choice selections and were not re-selected for the combination.

P12 (support and validity checks): no arm of its own; the diagnostics (support, empty and single-case rows, true-class mass, split gradient norms, clipping) are recorded on every new unit, checked by `tests/test_t1_audit_ablate_20261208.py::test_family_table_and_state_round_trip`; `all` has 0 empty rows.

P13 (gradient-audit items off the T1 path): not tested and not trained; the five items are not on the T1 all-case path (no adapter in the core, sampling off, identity-based bias estimator, F uses nominal residual scores, no ramp), and the core bugs cannot be fixed here because nnknn_model.py is shared with Table 1.

Diagnostics: `all` removes negative glocal weight entries and most collapsed top-1 rows (w_neg_entry_share 0.0000 vs 0.2001 for `ac`; top1_collapsed_share 0.0119 vs 0.1053), but 30 of its 87 units hit the epoch budget against 13 for `ac`.

**Conclusion.** The evidence fails to detect a difference between the full audited combination and the control: over all 29 tasks, `all` vs `ac` gives GMR 1.006 (Holm p 1.000) with retrieval only and GMR 0.990 (Holm p 0.877) with the pair-RF adapter, and `all` vs `acft` is also no detectable difference in every scope. Retrieval-only results split by family: classification leans better (GMR 0.912, Holm p 0.068) and regression leans worse (GMR 1.104, Holm p 0.096), but neither survives correction; once the pair-RF adapter is added both move towards 1 (0.976 and 1.003, Holm p 0.495 and 0.804). No single choice reverted from `all` gives a detectable difference, and the only uncorrected interaction signal (P4a, ret, p 0.016) is not corrected for the six interaction tests and does not appear with the adapter. Caveats: exploratory, our choice, not a PI decision; 3 seeds; coefficients and temperature were not re-selected inside the combination, several grids chose an edge, `all` hit the epoch budget on more units, and no detectable difference is not evidence of equivalence. Recommendation: no accuracy reason either way for the T1 default with the pair-RF adapter; adopt the audited choices for correctness (in the diagnostics they remove negative weights and most collapsed top-1 rows). The two retrieval choices the audit asks to keep off, Entmax15 and the pre-top-k mask, stay off: they are the only single choices whose reversal raised retrieval-only error after correction.

Full tables: neural-cbr/results/t1/audit_ablate_20261208_r760/audit_points/ALL-headline.md, P12-support-and-validity-checks.md, P13-not-applicable-gradient-audit-items.md, ../ablation_matrix.md, ../interactions.csv, ../selected.csv
