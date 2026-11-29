# RF-initialized differentiable pair-forest comparison

Protocol fixed November 28, 2026, before test evaluation. Study: `sf1`.

## Question and scope

Can exact soft routing preserve retrieved-only RF adaptation quality, and does
joint training improve over the same adapter with frozen retrieval? RF gating is
deferred. This experiment retains explicit split nodes, child branches and leaf
predictions; it does not distill trees into an MLP.

The first local CPU comparison uses Airfoil, Yacht and Diabetes, seeds 40/41/42,
with the exact recorded splits and preprocessing. Airfoil has a learned 32/16
embedding, making it the real-data test of gradients through pair coordinates.
Yacht and Diabetes use fixed input representations; their joint runs can update
retrieval activations and forest parameters but cannot learn an absent encoder.
This is a small regression comparison, not a new 14-dataset benchmark.

## Initialization and architecture

Reuse the completed `ar3` retrieved-only RF winner for each split, selected between
leaf sizes 5 and 20. Keep all 64 trees, maximum depth 12, actual irregular topology,
feature choices, thresholds and leaf values. Do not prune or replace the input
interface. The historical hard RF, retrieval and NN-CDH results are read from
recorded units, never retrained.

Each pair uses `[z_query, z_case, z_query - z_case]`, with the original training-only
representation mean/std fixed throughout this study. Its regression correction is
`(F(query,case) - F(case,query))/2`. The query prediction is its original retrieval
prediction plus the activation-weighted average of those case corrections.

At node n, right probability is
`sigmoid((u[feature_n] - threshold_n)/(temperature * feature_scale_n))`.
Feature indices and topology are fixed; thresholds and scalar leaves are learned.
Feature scales are the SDs of the original retrieved training-pair coordinates in
both orientations, using a scale of 1 when SD is below 1e-6. Temperatures are fixed
candidates 0.03 and 0.10. There are no temperature or oblique-weight parameters.

Level-wise probability propagation computes the exact expectation over every
leaf and averages all trees equally. Only existing nodes are stored. Training uses
float32 soft arithmetic; an independent hard import check uses sklearn's float32
input conversion with the original float64 thresholds/leaves. Its validation
predictions must match the source RF within 1e-12 absolute/relative tolerance.
Finite, already-imputed inputs are required; NaN routing is not supported.

The reusable implementation also supports classification pair affinity with
trainable leaf logits, averaging probabilities and retaining the existing prior
redistribution to class solutions. Soft initialization adds 1e-6 to each leaf
class probability and renormalizes. Hard import checks use unsmoothed values.
Classification has synthetic correctness tests only in this first study.

## Training and comparison

1. Import and audit the RF. Record a forward/backward runtime probe with no update.
2. For each temperature, fit the forest with retrieval frozen for at most 12
   epochs, patience 4. Adam learning rate 0.003, no adapter weight decay, gradient
   norm cap 5. Batch size 64, accumulated microbatches of 8 queries. The training
   unit is a complete query neighborhood, not an independently weighted pair row.
3. Select the temperature and checkpoint using validation final loss, then error,
   then candidate ID. Within a run, ties keep the earlier checkpoint. Epoch zero
   (the softened imported model) is eligible.
4. Continue that same selected adapter and its selected Adam state for up to 12
   further epochs/patience 4 in two arms: frozen retrieval control and joint
   fine-tuning. Both receive the same shuffle seed and adapter optimizer/budget.
5. Joint training continues the pretrained retrieval Adam moments at 0.1 times
   each original group's learning rate. It recomputes current query and case
   features and neighborhoods on every microbatch. Top-k membership remains a
   discrete operation, as in the core; gradients flow through the selected
   activations and continuous pair features.
6. After all candidates for a split are complete, evaluate the three selected
   soft models on test: initial frozen stage, frozen continuation, joint
   continuation. Test labels do not select temperature, epochs or model settings.

Frozen loss is final MSE. Joint loss is
`L_final + original_w_pre * L_pre + original_w_near * L_near + case_bias_penalty`,
where `L_near` is the original activation-weighted learned distance divided by the
saved training near-scale. Preserve the original case-bias coefficient and
retrieval optimizer weight decay. Diabetes has no earlier locality term, so its
coefficient is zero. Final MSE has coefficient 1. No NN-CDH residual-target loss,
small-correction penalty, gate loss or distillation loss is added. The old NN-CDH
objectives and training budgets differ; their scores are historical references,
not claims of an equal-budget architectural comparison.

Validation selection can keep the initial softened checkpoint or the initial
continuation checkpoint; it cannot silently fall back to hard RF. Report hard RF
separately even if every soft alternative is worse.

## Recording, checks and reporting

Code is in `model/t1/soft_forest.py`, `model/t1/soft_forest_training.py` and
`tools/t1_soft_forest.py`; this is stage-only work with no shared-core changes.
All commands require `--study`. Units are `runs/t1/sf1/sf_v1/<dataset>/<step>/s<seed>`:
`i` import, `w0/w1` frozen temperature candidates, `f/j` continuations, and
`ew/ef/ej` selected tests. Every complete unit is reused before fitting/inference.
Epoch resume includes current/best models, both optimizers and RNG state. The
selected optimizer state corresponds to the selected epoch, not the last epoch.

Focused tests cover import parity at threshold boundaries, irregular trees and
stumps, per-tree probability mass, numerical gradients, pair antisymmetry/class
semantics, correction-only encoder gradients, self-exclusion, held-out-label
isolation, serialization, resume, validation-only choice and completed-unit reuse.

Read-only summaries go to `results/adaptation_improvement/sf1/`. Human-written
results go to `reports/`. Report per-dataset means and seed SDs, equal-dataset mean
RMSE, correction direction/overshoot and helpful/harmful squared error, model size
and runtime, neighborhood drift and activation-weighted target distance. Gradient
probes separate the forest-feature path from the direct prediction/weight path;
nonzero gradients are a mechanism check, not proof they improve generalization.

The architecture is inspired by probabilistic routing in [Deep Neural Decision
Forests, ICCV 2015](https://www.cv-foundation.org/openaccess/content_iccv_2015/papers/Kontschieder_Deep_Neural_Decision_ICCV_2015_paper.pdf).
RF initialization, fixed axis-aligned splits and regression leaf-gradient training
are this project's extension, not a reproduction of that paper's algorithm.

## Local invocation

Use the existing project launcher from the outer workspace with uv:

```text
uv run python "adaptation improvement/code/run_soft_forest_experiment.py" --study sf1 --workers 3
uv run python "adaptation improvement/code/run_soft_forest_experiment.py" --study sf1 --mode summarize
```

The launcher selects the existing environment and CPU settings. Individual jobs
can also run `tools/t1_soft_forest.py --study sf1 --tasks regression__airfoil --seeds 40`
from the adaptation worktree under that same environment. No remote host is needed.

## Classification follow-up

Study `sfc1` applies the same temperatures, optimizer budgets, frozen controls and
validation checkpoint rule to the seven classification datasets and seeds 40/41/42.
The paired hard references are the recorded retrieved-only sequential RF (`ar3`)
and alternating RF (`ar4`), along with the saved retrieval predictions. The task
loss is multiclass negative log likelihood on the final class probabilities, with
the same coefficient of one in both training arms. The joint arm also includes
the original retrieval and locality terms. Report test error and log loss with
equal dataset weights, and include query-pooled metrics for comparison.

```text
uv run python "adaptation improvement/code/run_soft_forest_experiment.py" --study sfc1 --workers 6 --tasks classification__iris classification__wine classification__breast_cancer classification__balance classification__digits classification__zebra classification__zebra_special
```

For the read-only summary, add `--mode summarize` with the same study and tasks.
The independent audit takes the same `--study` and `--tasks` on
`tools/t1_soft_forest_audit.py` from the adaptation worktree.
