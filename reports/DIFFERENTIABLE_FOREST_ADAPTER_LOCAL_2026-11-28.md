# Differentiable forest adaptation: implementation and local results

November 28, 2026. Local CPU studies `sf1` and `sfc1` cover three regression
datasets and seven classification datasets, each with seeds 40, 41 and 42.

**The differentiable forest enables end-to-end joint training. Predictive gains
were too small and inconsistent to establish a practical advantage.** The final
loss updates the forest and reaches the learned retrieval embedding through
the soft splits. We verified that gradient on Airfoil, Wine and Balance. The
retriever still chooses its top-k neighbors discretely.

- **Regression (`sf1`).** Joint training lowers mean RMSE **0.27%** against the
  matched frozen continuation, with Yacht improving and Airfoil and Diabetes
  slightly worsening. The initial frozen soft forest already captures most of
  the difference from hard RF. [Regression summary](../results/adaptation_improvement/sf1/summary.md).
- **Classification (`sfc1`).** Joint training lowers mean error from **3.354% to
  3.313%** against the matched frozen continuation and raises mean log loss from
  **0.131386 to 0.134069**. Alternating hard RF scores **3.255%** error on the
  same splits. [Classification results](#classification-follow-up).

Wrong-direction corrections on the regression subset are still frequent, at
**33.04%** for hard RF and **32.52%** for joint soft RF. [Correction behavior](#retrieval-and-adaptation-behavior).

## What was implemented

The adapter remains an explicit forest. It retains every source RF tree's actual
split nodes, feature choices, branches and leaves, including irregular depths
and stumps. Internal thresholds and leaf predictions become trainable parameters.
There is no MLP student, tree distillation or apply/skip adaptation gate.

For pair input `u = [z_query, z_case, z_query - z_case]`, an internal node uses:

```text
p_right(u) = sigmoid((u[split_feature] - threshold) / (temperature * feature_scale))
p_left(u)  = 1 - p_right(u)

tree_output(u) = sum_leaf P(reach leaf | u) * leaf_value
F(u)          = mean_tree tree_output(u)

delta(q, i)   = [F(q, i, q-i) - F(i, q, i-q)] / 2
final(q)      = retrieval_prediction(q) + sum_i weight(q, i) * delta(q, i)
```

The expectation includes every leaf, with exact soft probability propagation;
there is no sampled path or straight-through gradient. Forests are stored by
their actual node levels, without padding each tree to a complete binary tree.
The antisymmetric pair rule and weighted case aggregation match the old RF
interface. Inputs and preprocessing were preserved.

Joint training recomputes both query and case representations on each microbatch.
Gradients reach retrieval through the forest's pair inputs as well as the existing
retrieval prediction and activation weights. Split feature IDs, topology and
top-k neighbor IDs remain discrete and fixed within each forward computation;
neighbor membership can change on the next computation as retrieval changes.

The architectural reference is probabilistic routing in [Deep Neural Decision
Forests, ICCV 2015](https://www.cv-foundation.org/openaccess/content_iccv_2015/papers/Kontschieder_Deep_Neural_Decision_ICCV_2015_paper.pdf).
This implementation uses **RF-initialized axis-aligned soft forests with gradient
updates to regression leaves**. It is an extension for our adapter, rather than
a reproduction of that paper's classification training algorithm. Oblique splits
are not implemented in this first experiment.

Classification keeps the symmetric same-class probability for each pair. Its
soft leaves use logits and average probabilities, with a 1e-6 smoothing policy.
The [classification follow-up](#classification-follow-up) uses this same adapter.

Code: [forest/import/pair integration](../model/t1/soft_forest.py),
[resumable training](../model/t1/soft_forest_training.py),
[recorded experiment driver](../tools/t1_soft_forest.py),
[protocol](../docs/ADAPTER_SOFT_FOREST_EXPERIMENT.md).

## Comparison design

Each split reuses its completed `ar3` retrieved-only RF winner: all 64 trees,
maximum depth 12, with leaf size 5 or 20 previously selected on validation.
No historical baseline was retrained.

The frozen first stage tries fixed temperatures **0.03 and 0.10**, learning
thresholds and leaves for at most **12 epochs**, patience **4**. Temperature is
scaled per input coordinate by training-pair feature SD. The original training
representation normalization remains fixed. Validation chooses the temperature
and checkpoint, including the untrained softened checkpoint at epoch zero.

Both continuation arms start from that same selected adapter **and its selected
Adam state**, and get up to 12 additional epochs/patience 4. The frozen control
keeps retrieval unchanged. Joint continuation uses the pretrained retrieval Adam
moments at **0.1 times** each original learning rate. Adapter Adam uses **0.003**,
no weight decay, and gradient cap 5. Batch size is 64, accumulated from
microbatches of 8 complete query neighborhoods.

Frozen loss is final MSE. Joint loss adds the original retrieval loss and existing
locality/case-bias regularization, using the saved locality scale and coefficients.
It does not add NN-CDH residual-target supervision or a new correction penalty.
Training queries exclude their own case identity. Validation/test cases never
enter the training case store. The test split is evaluated only after selection.

Airfoil has a learned 32/16 embedding. Yacht and Diabetes use fixed input
representations, so their joint runs update retrieval activations and forest
parameters without an encoder gradient path. This distinction is essential when
interpreting the joint results.

Historical NN-CDH and alternating-RF references use different training budgets
and objectives. They provide performance context. The two soft continuation arms
provide the matched comparison of allowing retrieval updates.

## Prediction results

Lower RMSE is better. Dataset means average three seeds; the final column weights
the three datasets equally. These numbers must not be compared directly to the
seven-dataset means in the older alternatives report.

| Model | Airfoil | Yacht | Diabetes | Mean |
| --- | ---: | ---: | ---: | ---: |
| Frozen retrieval | 0.213374 | 0.114986 | 0.765795 | 0.364718 |
| Hard RF, sequential | 0.197826 | 0.052150 | 0.763927 | 0.337968 |
| Hard RF, alternating | 0.196877 | 0.050567 | 0.766339 | 0.337928 |
| Original NN-CDH, sequential, 20% dropout | 0.211313 | 0.063068 | 0.768434 | 0.347605 |
| Original NN-CDH, joint, 20% dropout | 0.206413 | 0.065680 | 0.769035 | 0.347043 |
| Query-aware + prediction NN-CDH, joint, 20% dropout | 0.211032 | 0.055984 | **0.763191** | 0.343403 |
| Soft RF, frozen first stage | 0.194576 | 0.048575 | 0.764141 | 0.335764 |
| Soft RF, frozen continuation | **0.193614** | 0.050683 | 0.764141 | 0.336146 |
| Soft RF, joint continuation | 0.194283 | **0.046814** | 0.764581 | **0.335226** |

![Per-dataset means and individual seeds](../results/adaptation_improvement/sf1/comparison.png)

| Main comparison | Airfoil mean ± seed SD | Yacht mean ± seed SD | Diabetes mean ± seed SD |
| --- | ---: | ---: | ---: |
| Hard RF, sequential | 0.197826 ± 0.015139 | 0.052150 ± 0.012452 | 0.763927 ± 0.144484 |
| Soft RF, frozen first stage | 0.194576 ± 0.017765 | 0.048575 ± 0.008856 | 0.764141 ± 0.144789 |
| Soft RF, frozen continuation | 0.193614 ± 0.018825 | 0.050683 ± 0.005045 | 0.764141 ± 0.144789 |
| Soft RF, joint continuation | 0.194283 ± 0.017904 | 0.046814 ± 0.007057 | 0.764581 ± 0.143697 |

The soft replacement improves Airfoil and Yacht over hard sequential RF, while
Diabetes is essentially unchanged and slightly worse. Joint versus matched frozen
continuation changes RMSE by **+0.35% on Airfoil, -7.63% on Yacht, and +0.06% on
Diabetes**. Its aggregate advantage comes from Yacht.

Validation retains the starting joint checkpoint in **3/9 splits**, including
two of the three Airfoil splits. All three Diabetes frozen continuations retain
their starting checkpoints. Extra training is frequently unhelpful here.

The ranking also depends on weighting: pooled test RMSE is **0.378419** for frozen
continuation and **0.378682** for joint, whereas the equal-dataset mean favors
joint. The pooled metric gives Airfoil more weight because it has more test rows.
Three seeds and repeatedly examined local splits do not establish significance
or a general model ranking. [Per-task/seed variability](../results/adaptation_improvement/sf1/tasks.csv).

## Did the new gradient path work?

Yes. Each joint epoch probes gradients through forest pair features while
detaching the direct retrieval prediction and activation-weight paths. A separate
probe retains only those direct paths. Synthetic tests verify that the two
gradient contributions sum to the full final-loss gradient.

| Dataset | Pair-feature gradient probes with nonzero retrieval gradient | Maximum norm | Interpretation |
| --- | ---: | ---: | --- |
| Airfoil | 20 / 20 | 0.268308 | Gradients reach the learned embedding through the forest |
| Yacht | 0 / 36 | 0 | Fixed representation; only the direct retrieval/weight path can update retrieval |
| Diabetes | 0 / 14 | 0 | Fixed representation; only the direct retrieval/weight path can update retrieval |

These are first-microbatch probes across executed epochs, including checkpoints
later rejected by validation. They are not counts of retained updates or evidence
that every derivative is useful. Only one Airfoil split retains joint updates;
the frozen continuation has the better Airfoil mean. The current results therefore
**do not establish a benefit from the newly differentiable forest-input path**.
Yacht's improvement cannot be attributed to that path because it has no learned
embedding in this configuration.

## Retrieval and adaptation behavior

The next table compares the selected joint core with its original frozen core.
Neighbor target gap is the activation-weighted absolute difference between each
retrieved target and the query target, averaged over test queries. Lower means
more label-similar retrieval; test labels are used only for this diagnostic.

| Dataset | Retrieval RMSE before → after | Neighbor target gap before → after | Test neighborhoods changed |
| --- | ---: | ---: | ---: |
| Airfoil | 0.213374 → 0.213435 | 0.376510 → 0.377586 | 16.72% |
| Yacht | 0.114986 → 0.113106 | 0.090676 → 0.077704 | 36.56% |
| Diabetes | 0.765795 → 0.766082 | 0.803697 → 0.803118 | 7.49% |

Yacht improves both prediction and this retrieval diagnostic. Airfoil's retrieval
quality slightly worsens on average. Preserving a locality term does not by itself
guarantee better label similarity.

Correction counts below pool **1,356 test evaluations**, including repeated
observations across seeds. Every method makes a non-negligible correction in all
these evaluations. Wrong direction means the correction opposes the required
residual, using tolerance 1e-8. Harmful overshoot means moving in the correct
direction by more than twice the required amount. Each adapter is measured
against its **own selected retrieval prediction**.

| Adapter | Wrong direction | Harmful overshoot | Any increased squared error | Mean absolute correction |
| --- | ---: | ---: | ---: | ---: |
| Hard RF, sequential | 448 / 1,356 = 33.04% | 7.23% | 40.27% | 0.090290 |
| Soft RF, frozen first stage | 450 / 1,356 = 33.19% | 6.42% | 39.60% | 0.071253 |
| Soft RF, frozen continuation | 464 / 1,356 = 34.22% | 5.83% | 40.04% | 0.072063 |
| Soft RF, joint continuation | 441 / 1,356 = 32.52% | 6.64% | 39.16% | 0.071507 |

For hard RF, harmful corrections add **36.548** summed squared error and helpful
ones remove **43.827**. For joint soft RF, these totals become **31.274** and
**39.691**. Soft forests generally make smaller corrections, reducing harm and
some benefit. The net improvement is modest; the high error-direction rate remains.
The earlier **33.38%** figure covered all seven regression datasets, whereas
**33.04%** here is the three-task hard-RF subset.

Evidence: [pooled behavior](../results/adaptation_improvement/sf1/pooled_behavior.csv),
[per-split behavior](../results/adaptation_improvement/sf1/behavior.csv),
[training/gradient history](../results/adaptation_improvement/sf1/history.csv),
[selected retrieval diagnostics](../results/adaptation_improvement/sf1/comparisons.csv).

## Cost and verification

All source trees are retained. For scalar regression, one parameter per split
threshold and leaf value makes the trainable scalar count equal to the node count.

| Dataset | Adapter nodes/parameters across seeds | Adapter parameter + buffer storage | Four-candidate training wall-time sum per split |
| --- | ---: | ---: | ---: |
| Airfoil | 33,266–73,290 | 2.60–5.73 MiB | 12.5–17.2 minutes |
| Yacht | 13,124–13,406 | 1.03–1.05 MiB | 40.7–42.5 seconds |
| Diabetes | 15,294–15,750 | 1.20–1.23 MiB | 40.1–62.2 seconds |

These are recorded local CPU wall times with concurrent jobs, not isolated speed
benchmarks. Tensor storage excludes autograd intermediates and optimizer state.
Exact soft routing is substantially more expensive than visiting one hard path.
Microbatches bound memory without pruning branches. See [import/size measurements](../results/adaptation_improvement/sf1/imports.csv)
and [candidate runtimes](../results/adaptation_improvement/sf1/candidates.csv).

Verification completed:

- **37 focused tests pass:** 14 soft-forest checks plus 23 existing RF/alternating
  forest checks. They cover irregular trees and stumps, class ordering/probability
  mass, float32 threshold-boundary fidelity, finite-difference gradients, pair
  symmetry, real correction-path encoder gradients, zero-retrieval-rate parity,
  self-exclusion, held-out-target isolation, learned-state serialization, exact
  interruption recovery, validation-only selection and complete-unit reuse.
- All **9 real RF imports** match saved validation predictions to a maximum
  absolute difference of **2.22e-16**. Original RF topology and values are independently
  compared to saved soft-import metadata.
- **72 new units** are complete: 9 imports, 36 candidate fits and 27 selected tests.
  Independent checks validate all candidate states and selected test metrics.
  All 72 units replay with fitting, inference and model/data reconstruction
  disabled; all 36 candidate resume directories are retained.
- The summary verifies **81 comparison rows**, including 54 historical reference
  evaluations. Import smoke and the shared-core manifest check pass. No core file
  or published Table 1 path was changed. The figure was visually checked.

Evidence: [reader audit](../results/adaptation_improvement/sf1/audit.json),
[independent audit](../results/adaptation_improvement/sf1/independent_audit.json),
[focused tests](../../../logs/sf1_focused_tests.log),
[launcher](../../../logs/sf1_launcher.log),
[audit log](../../../logs/sf1_audit.log),
[test implementation](../tests/test_t1_soft_forest.py),
[read-only audit tool](../tools/t1_soft_forest_audit.py).

## Decision

Keep the soft forest as an experimental option for joint optimization. Use the
hard RF and frozen soft forest as performance references. The most direct way
to measure the new gradient’s contribution in a later study would be a matched
joint run with the forest-input gradient detached.

Run or resume through the [local launcher](../../run_soft_forest_experiment.py)
with `--study sf1`; it detects completed units before computation. Use `--mode
summarize` to regenerate the summaries from recorded units. The [protocol](../docs/ADAPTER_SOFT_FOREST_EXPERIMENT.md)
lists exact settings and commands. Generated results and logs are local and
git-ignored; this report includes the principal findings for collaborators who
receive only the tracked documents.

## Classification follow-up

Study `sfc1` used the same local splits and seeds 40/41/42 for Iris, Wine, Breast
Cancer, Balance, Digits, Zebra and Zebra Special. Each split starts from the saved
64-tree retrieved-only RF and its pretrained retriever. The runner fits the two
frozen temperature candidates and selects on validation log loss, with error as
the tiebreaker. The matched frozen and joint continuations start from the same
selected soft checkpoint and Adam state, each with up to 12 further epochs and
patience 4. The joint arm continues the retrieval optimizer at one tenth of its
original learning rates. [Protocol](../docs/ADAPTER_SOFT_FOREST_EXPERIMENT.md#classification-follow-up).

| Model | Mean test error ↓ | Mean test log loss ↓ |
| --- | ---: | ---: |
| Frozen retrieval | 11.680% | 1.071200 |
| Hard RF, frozen retrieval | 3.325% | 0.136105 |
| Hard RF, alternating | **3.255%** | 0.165299 |
| Soft RF, frozen first stage | 3.354% | 0.133634 |
| Soft RF, frozen continuation | 3.354% | **0.131386** |
| Soft RF, joint continuation | 3.313% | 0.134069 |

Each dataset contributes equally after averaging its three seeds. Joint training
cuts error by **0.041 percentage points** versus frozen continuation while mean
log loss rises by **0.002683**. In the 21 paired split comparisons, the joint arm
has lower error on 3, equal error on 16 and higher error on 2. The hard alternating
RF has the lowest error among these retrieved-only forest variants. The frozen
soft continuation has the lowest mean log loss. [Per-seed results](../results/adaptation_improvement/sfc1/comparisons.csv).

| Dataset | Test error, frozen → joint | Log loss, frozen → joint |
| --- | ---: | ---: |
| Iris | 5.556% → 4.444% | 0.160681 → 0.180471 |
| Wine | 3.704% → 5.556% | 0.110838 → 0.128702 |
| Breast Cancer | 2.339% → 2.339% | 0.089549 → 0.089109 |
| Balance | 5.867% → 5.600% | 0.206738 → 0.190705 |
| Digits | 2.222% → 2.222% | 0.084710 → 0.083555 |
| Zebra | 0.000% → 0.000% | 0.037561 → 0.039798 |
| Zebra Special | 3.788% → 3.030% | 0.229626 → 0.226142 |

On Wine and Balance, which use learned embeddings, gradients reach the retriever
through the forest’s predicted pair probabilities. That isolated path was nonzero
on 21 of 29 Wine epoch probes and all 28 Balance probes. Balance improves on both
metrics and Wine worsens on both. The other five datasets use fixed features, so
their retrieval gradients flow through the case weights and retrieval objective.
Across all 21 splits, validation retained new retrieval parameters in 17 and
kept the starting joint checkpoint in 4. [Gradient and validation history](../results/adaptation_improvement/sfc1/history.csv).

Pooled over 2,193 test evaluations across the three seeds, joint training makes
67 errors versus 68 for frozen continuation. Pooled log loss also improves from
0.118039 to 0.116210. This average gives more weight to larger test sets. With each
dataset weighted equally, the log-loss increases on Iris and Wine outweigh the
gains elsewhere. [Pooled outcomes](../results/adaptation_improvement/sfc1/pooled_behavior.csv).

All 168 run units completed, covering 21 RF imports, 84 candidates and 63
selected test evaluations. The largest hard-import probability difference on
validation was 4.44e-16. The audit verified class probabilities, recomputed test
metrics, and replayed all units with training and inference disabled. All 37
focused tests and the core manifest check passed. [Audit](../results/adaptation_improvement/sfc1/independent_audit.json).
