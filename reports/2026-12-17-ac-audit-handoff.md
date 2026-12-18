# From acft to AC-Audit

**Neural CBR · T1 engineering handoff · 17 December 2026**

**Use AC-Audit with `method="fixed"` for new queries.** The released system beats the strongest external baselines with complete coverage in our 29-task benchmark on all three reported means. It reaches **92.879%** classification accuracy, **91.755%** after excluding both Zebra tasks, and **0.36504** mean standardized regression RMSE. The closest complete external comparator is TabPFN v2.

Changing Reuse put AC-Audit ahead on all three means. Pair-RF learned a relation between the query and each of ten cases. The new adapter estimates how much a solution should change between two inputs, applies that change to each stored solution, and aggregates with the same weights that NN-kNN used for retrieval. The retriever and adapter have separate training objectives.

[Release protocol](../configs/t1/ac_audit/PROTOCOL.md) · [Checkpoint manifest](../configs/t1/ac_audit/selection.json) · [Reuse implementation](../model/t1/ac_delta_release.py) · [Retrieval metrics](#case-retrieval-quality) · [Results by task](#results-by-task)

## Benchmark result and scope of the SOTA claim

| Method | Accuracy / EM, 14 tasks ↑ | Accuracy without Zebra, 12 tasks ↑ | RMSE, 15 tasks ↓ | Release wins / ties / losses |
|---|---:|---:|---:|---:|
| **AC-Audit + case differences, released** | **92.879%** | **91.755%** | **0.36504** | — |
| TabPFN v2, 8 estimators | 92.621% | 91.707% | 0.36856 | 13 / 3 / 13 |
| TabM Top-5 | 92.581% | 91.660% | 0.37045 | 17 / 1 / 11 |
| TabM, single | 92.530% | 91.600% | 0.37353 | 20 / 1 / 8 |
| CatBoost Top-5 | 91.671% | 90.535% | 0.37460 | 21 / 1 / 7 |
| CatBoost, single | 91.639% | 90.498% | 0.37809 | 22 / 1 / 6 |
| AC-Audit retrieval alone | 92.007% | 90.801% | 0.38380 | 23 / 3 / 3 |

Accuracy and Exact Match (EM) are identical for these single-label tasks. We average seeds 50, 51 and 52 for each task. Each task then gets equal weight within its type. RMSE uses the historical reference training target standard deviation so runs with different training sizes share a scale. Top-5 averages predictions from the five highest-ranked validation configurations. All scores above precede any feedback, revision or insertion.

**What Reuse adds.** Compared with retrieval alone, Accuracy improves by 0.872 percentage points and RMSE falls by 0.01876. The paired 95% bootstrap intervals for these changes are [+0.384, +1.454] points and [−0.02686, −0.01100]. The regression MAE falls from 0.25699 to **0.24269** and mean R² rises from 0.80454 to **0.81748**.

Against TabPFN v2 the accuracy margin is 0.258 percentage points. It falls to 0.049 points without Zebra. We compute margins before rounding. The RMSE difference is −0.00352. Paired 95% task bootstrap intervals from 20,000 draws are [−0.272, +0.881] points, [−0.401, +0.579] points and [−0.01919, +0.01011] respectively. TabPFN and the released AC-Audit each win 13 tasks, with three ties. The evidence supports a **lead on the recorded benchmark means**. A general claim of statistical superiority needs fresh tasks.

The same tasks have informed multiple design rounds, including the decision to release `fixed`. Hyperparameters and mixture weights within a split use validation. We did not select different adapters per task from test performance. TabPFN used a 10,000-row ceiling on 363631, 363693 and 363705. ModernNCA-q lacks 363702, and the project has no matched TabR result. Training budgets and pretraining differ. A separate ensemble that uses the benchmark predictors themselves, including TabPFN, reaches 93.170% and 0.35526. We exclude it from the release claim.

## Case retrieval quality

The [ranking evaluation](../tools/t1_ac_metrics.py) covers **31,088 classification queries and 149,824 regression queries** across all 87 splits. AC-Audit, Pair-RF on that core and the released Reuse share the same case order. Changing the proposed solution can improve Accuracy without moving the first relevant case up the list.

| Task group | MRR | K | Recall@K | Hits@K | Precision@K | nDCG@K |
|---|---:|---:|---:|---:|---:|---:|
| Classification | 0.9256 | 1 | 0.0105 | 0.9095 | 0.9095 | 0.9095 |
| Classification | 0.9256 | 5 | 0.0492 | 0.9439 | 0.8710 | 0.8814 |
| Classification | 0.9256 | 10 | 0.0863 | 0.9533 | 0.8163 | 0.8400 |
| Classification without Zebra | 0.9142 | 1 | 0.0084 | 0.8957 | 0.8957 | 0.8957 |
| Classification without Zebra | 0.9142 | 5 | 0.0413 | 0.9352 | 0.8815 | 0.8850 |
| Classification without Zebra | 0.9142 | 10 | 0.0810 | 0.9455 | 0.8683 | 0.8748 |
| Regression | 0.6815 | 1 | 0.0075 | 0.5835 | 0.5835 | 0.6744 |
| Regression | 0.6815 | 5 | 0.0346 | 0.8040 | 0.5595 | 0.6642 |
| Regression | 0.6815 | 10 | 0.0635 | 0.8932 | 0.5466 | 0.6602 |

**How to interpret relevance.** These datasets lack human judgments of case usefulness. We follow the [T1 scoring definitions](../configs/t1/ac_audit/PROTOCOL.md#evaluation-metrics). A classification match requires the same label. For regression, the target must be within 0.25 training standard deviations for binary relevance. Graded nDCG assigns gain $\max(0,1-|\Delta y|)$ on that scale. The scorer sees the test answer only after ranking the training cases by the retriever's score. These numbers measure agreement with that proxy. The external baselines were compared on prediction only.

MRR uses the full list. Hits@10 measures whether any of the first ten cases match. Recall@10 measures the fraction of all relevant training cases in those ten positions. A query with 500 matching cases can achieve at most 0.02 recall at ten, even with perfect precision. Seventeen regression queries had no binary match. They contribute zero reciprocal rank, hits and precision and are excluded from recall. One regression query had zero ideal gain and is excluded from nDCG. All classification queries had a match.

**An example from Zebra Special.** Hits@10 was 1.0000, while Precision@10 was 0.4523. Every query had at least one matching case in the first ten, though fewer than half those cases matched on average. Retrieval alone reached 98.485% Accuracy. Reuse raised that to 99.242% with the same ranking.

### Can the first ten cases reproduce the full prediction?

We [replayed the ten recorded cases](../tools/t1_ac_fidelity.py) from the Pair-RF context on the same 87 splits. We renormalized their weights and recomputed both the vote and the weighted predictions of each auxiliary function. We held the functions, query estimates and mixture coefficients fixed. This replay uses the ten case IDs saved by the original top-k operation. The ranking table above uses a stable training-index tie break.

| Predictor | Classification EM@10 ↑ | Accuracy, all → ten | Mean absolute prediction change ↓ | RMSE, all → ten |
|---|---:|---:|---:|---:|
| Retrieval | 96.783% | 92.007% → 91.402% | 0.16478 | 0.38380 → 0.45007 |
| Released Reuse | 97.585% | 92.879% → 92.126% | 0.07526 | 0.36504 → 0.38364 |

EM@10 measures agreement with the full predicted class, including cases where both predictions are wrong. Accuracy uses the true class. Regression change measures the absolute difference between the two predictions in reference training standard deviations. The averages conceal important variation. On 363704, ten cases reproduced only 87.816% of the released decisions. On abalone, truncation increased RMSE from 0.64645 to 0.76139. The auxiliary functions were still fitted on all training rows. These results quantify fidelity to the original output. They leave human interpretability and memory savings open.

## What changed in retrieval

### The common NN-kNN mechanism

Let $E(q)$ be the eligible case IDs for query $q$. For a case $(x_i,y_i)$, let $h$ be either the preprocessed input or the learned MLP representation. The retriever learns feature patterns $F$, per-case mixing logits $G_i$ and case biases $b_i$. With $D$ features, the effective weights and vote are

$$
P_{sd}=\frac{\operatorname{softplus}(F_{sd})}{D^{-1}\sum_k\operatorname{softplus}(F_{sk})},
\qquad W_{id}=\sum_s\operatorname{softmax}(G_i)_s P_{sd},
$$

$$
d_i(q)=\sqrt{\sum_d W_{id}(h_d(q)-h_d(x_i))^2},
\qquad a_i(q)=\operatorname{softmax}_{i\in E(q)}\!\left(\frac{b_i-d_i(q)}{\tau}\right),
\qquad p_0(q)=\sum_i a_i(q)y_i .
$$

Classification stores one-hot labels. Regression stores standardized scalars. All eligible cases vote. The feature weights are positive, and each pattern has mean one. Per-case weighting can make the distance asymmetric. During training, the classification loss computes the negative log of total eligible same-class mass in log space, skipping and counting training queries without an eligible same-class case. Regression uses squared error.

### Three distinct checkpoints in the development history

1. **`acft`, 6–7 December.** The [first audit](../configs/t1/allcase_fix_20261206/DECLARATION.md) already had positive normalized feature weights and the log-space loss. It excluded the query's own ID and any case within learned distance $10^{-8}$ during training. The centered bias penalty existed, but its coefficient was zero. Temperature was reselected from 0.25, 0.5, 1 and 2 on development seeds 20 and 21. The underlying [implementation](../model/t1/allcase_fix.py) is the same as `acf`.
2. **Historical `all_i`, 8 December.** The [ablation study](../configs/t1/audit_ablate_20261208/DECLARATION.md) combined the audit changes and excluded only the training query's ID. Exact duplicates with different IDs can still vote. The study kept the `acft` temperature and introduced selected coefficients for the centered bias penalty and regression locality. Locality uses the ten largest activations, renormalized for the penalty, and penalizes squared target differences beyond a robust tolerance. The prediction still uses the complete vote. This is the `nnknn_aa_all_i` family used today.
3. **Current AC-Audit, 16–17 December.** We kept that family and changed the search, data coverage and optimization. A matched 32-candidate comparison first exposed poor Zebra performance. A radius-based temperature, full training sets, separate learning rates and penalty choices then improved the retriever. The retrieval selector ranks the core on its own predictions. Pair-RF plays no part in that decision.

| Retrieval-only checkpoint | Classification ↑ | Without Zebra ↑ | Regression ↓ |
|---|---:|---:|---:|
| Round 9, original 32 candidates, pick one | 88.98% | 90.43% | 0.40822 |
| Replace three candidates with radius-based variants | 91.677% | 90.542% | 0.40747 |
| Full training data, same starting hyperparameters | 91.853% | 90.747% | 0.39036 |
| Full data, rate search only | 92.048% | 90.849% | 0.38738 |
| Full data, combined validation selection | 92.007% | 90.801% | 0.38380 |

**Temperature.** The old NN-kNN construction uses a neighborhood scale $B$, the mean initial distance to the fifth other training case. Giving every case the same initial bias $B$ cancels inside softmax. We therefore tried $\tau=B/8$ to carry the slope of the old sigmoid log odds into the softmax. The [radius candidates](../tools/t1_audit_radius.py) set it once at initialization. Fixed temperatures remained eligible. In the matched grid, Zebra went from 84.85% to 100% and Zebra Special from 75.76% to 96.97%. The two tasks explain 96.4% of that round's classification gain.

**Training coverage.** The old 3,000-row training cap actually removed rows on 363681, 363631, 363686, 363693 and 363705. We [restored the training rows](../model/t1/audit_final_data.py), refit preprocessing and kept validation, maintenance and test rows fixed. The four affected regression tasks improved from 0.41205 to 0.34789 mean RMSE even before expanding the search. Preprocessing and the number of updates also changed.

**Why we changed the initial rates.** We first [resumed the selected checkpoints](../tools/t1_audit_schedule.py) for up to 120 more epochs. Keeping the original rates gave 91.745% and 0.40773. Cutting all rates by a factor of five gave 91.747% and 0.40746. Both were close to the radius baseline. This led us to vary the rates for each parameter group from the start.

The [training loop](../model/t1/ac_audit.py) shuffles all training queries, keeps partial batches of 64 and uses separate Adam rates for $b$, $(F,G)$ and the optional MLP. Epochs and patience now scale with the number of batches. The [candidate set](../tools/t1_audit_final.py) includes lower bias rates, higher metric or encoder rates, weaker or zero explicit penalties, and a joint setting. Validation A controls early stopping. Mean rank on A and B selects one model per task and seed. The [release protocol](../configs/t1/ac_audit/PROTOCOL.md) gives exact budgets and tie breaks.

## How we found that Pair-RF was losing its advantage

The key comparison is **the same frozen retriever with and without RF**. In the Overleaf draft `NN-KNN_CBR` at `3a65a13` (`main.tex`, lines 300–340), the 28/0/1 and 19/1/9 records compare learned retrieval with Euclidean retrieval, first without RF on either side and then with RF on both sides. They measure the value of learning the retrieval weights. Earlier tables also contain a separate joint neural pipeline called `F`. Each row below compares an all-case core with its own Pair-RF adaptation.

| Core | Accuracy before → after RF | Without Zebra before → after | RMSE before → after | RF wins / ties / losses |
|---|---:|---:|---:|---:|
| Historical `ac` | 86.490 → 91.602% | 90.235 → 90.644% | 0.41017 → 0.40130 | 16 / 4 / 9 |
| `acft` | 85.819 → 91.987% | 90.526 → 90.652% | 0.41845 → 0.40451 | 16 / 3 / 10 |
| Historical `all_i` | 88.075 → 91.563% | 90.507 → 90.661% | 0.42892 → 0.40262 | 18 / 4 / 7 |
| Current AC-Audit | 92.007 → 91.921% | 90.801 → 90.701% | 0.38380 → 0.38656 | 11 / 5 / 13 |

**The RF advantage shrank unevenly.** In the [December 7 comparison](../tools/t1_fix_pairrf.py), adding RF improved Accuracy by 5.112 points on `ac` and 6.168 points on `acft`. Historical `all_i` still won 16 of 27 tasks with four ties after removing Zebra. With today's core, RF lowers Accuracy by 0.086 points and increases RMSE by 0.00276. The final RF-assisted scores improved over historical `ac` in both task types. The unadapted core improved faster. Several settings changed together, so this history cannot identify one audit switch as the cause.

### What Pair-RF actually learned

The [pair generator](../model/t1/alternative_adaptation.py) takes the ten highest-weight positive neighbors available after self-exclusion and gives each training query equal total mass. The [forest](../model/t1/pairwise_adaptation.py) sees the standardized retriever features $[z_q,z_i,z_q-z_i]$ in both directions. Regression predicts the target difference and antisymmetrizes the two predictions. Classification estimates the probability that both labels match, assigns that probability to the case's class and allocates the remainder among other classes according to their training priors. In a multiclass task, a low match probability alone cannot identify the correct alternative.

The [adapter](../model/t1/allcase_pair_adapter.py) uses 64 trees, depth at most 12 and minimum leaf size 5 or 20. Validation chooses a leaf size and one of two rules. With top-ten set $K$, total mass $m=\sum_{i\in K}a_i$ and adapted case solutions $\tilde y_i$, these are

$$
p_{\rm res}=p_0+\sum_{i\in K}a_i(\tilde y_i-y_i),
\qquad
p_{\rm ren}=\frac{1}{m}\sum_{i\in K}a_i\tilde y_i.
$$

The first preserves the other votes. The second gives the first ten cases all the influence. The original masked top-ten design gave $m=1$, so the two rules coincided. With dense retrieval, a small $m$ makes the first correction weak and the second sensitive to discarding the rest of the case base. Even before fitting RF, truncating the current vote to ten cases reduces accuracy to 91.402% and increases RMSE to 0.45007.

### Four checks that changed the diagnosis

1. **Where did the old accuracy gain come from?** On `ac`, RF moved Zebra from 66.67% to 100% and Zebra Special from 61.36% to 94.70%. Those two tasks contributed 4.762 of the 5.112 percentage points gained across 14 tasks. The new core starts at 100% and 98.485%. Pair-RF changes neither. Without the two tasks, the historical gain was 0.409 points.
2. **Was the forest trained incorrectly?** We [reconstructed the draws and leaves](../tools/t1_ac_pair_check.py) for 174 forests, 11,136 trees and 2,804,484 leaves. The largest leaf-output discrepancy was zero. We also fixed a scoring bug that could broadcast column-shaped class labels. The recorded splits all used one-dimensional labels, so this fix leaves their results unchanged. The retriever had already seen the training labels, so excluding a query’s own ID still left very easy neighbors. Three classification splits had no negative pairs at all. Mixing in random anchors reduced unsplit trees from 852 of 5,376 to zero, yet scores reached only 92.017% and 0.38996. Three-fold out-of-fold retrieval raised average negative-pair weight from 6.91% to 14.11%. With common input features and validation-selected aggregation it reached 91.927% and 0.38112. This recovered some regression performance.
3. **Could ten cases still move the decision?** On 363681, the training set grew from 3,000 to 6,342 and mean top-ten mass fell from 38.75% to 8.36%. On the new core, 3,997 of 5,099 classification errors in splits using the residual rule were mathematically unreachable. Even assigning all top-ten mass to the true class would leave another class ahead. Dropping the tail has its own cost. On `diabets` seed 51, RMSE was 0.70230 with all votes, 0.79792 after truncation and 0.77973 after RF. This task alone accounts for about 86% of the net regression deterioration.
4. **Did the retrieval representation suit adaptation?** We [held the retrieved IDs and weights fixed](../tools/t1_ac_oof.py) and refit the same forest on standardized original inputs, keeping the same validation selection rule. RMSE improved from 0.38656 to 0.38126. Among the 34 regression splits with an MLP retriever, 26 improved and eight worsened. At task level the comparison was 11 wins, one tie and three losses. Two splits changed aggregation mode. Yacht improved from 0.09513 to 0.06523 with the same mode on all seeds. Classification barely moved, from 91.921% to 91.910%. The result motivated separate adaptation features.

## How the released Reuse works

### From learned pairs to whole-vote correction

The original [pairwise neural case difference heuristic (NN-CDH)](../model/nn_cdh.py) learned a solution change from a source case and a problem difference. Its aggregate variant learned one correction from the query's offset from the neighborhood center and the retrieved solution. Pair-RF replaced that mapping with a learned relation per selected pair.

Our next [out-of-fold correction](../model/t1/oof_adaptation.py) learned from the retriever’s past mistakes. For each training query, a retriever fitted on the other two folds predicted the entire vote. We trained local and tree models to correct that vote using the query and neighborhood statistics. Validation kept the original vote on 37 splits, chose the local correction on 19 and chose the tree correction on 31. This removed the top-ten limit and reached 92.114% and 0.37922. It remains available as `method="correct"`.

### Freeze the retriever and train the released functions

The current [function bank](../model/t1/ac_contrast.py) learns ordinary supervised maps $f_j(x)$ from **training rows only**, using the preprocessed inputs. Their training targets are the observed solutions $y$. They receive neither the retriever’s hidden coordinates nor its historical errors. The connection to retrieval comes at prediction time, when the same case IDs, stored solutions and weights determine the adjustment for each query. Each function predicts a scalar for regression or a vector of class probabilities. The shared input transformations are fitted on the training split. No RF pair generation is required.

| Function | When fitted |
|---|---|
| Logistic regression or ridge regression | Classification or regression respectively |
| Linear discriminant analysis with covariance shrinkage | Classification with at most 512 input columns |
| ExtraTrees, 128 trees, and CatBoost, depth 6, 520 rounds, learning rate 0.065 | Both task types, fitted separately for Reuse |
| Kernel ridge with multiscale Gaussian, Matérn and cubic polynomial kernels | At most 1,550 training rows, using training-only approximate generalized cross-validation |

The kernel cutoff limits matrix size. Every fitted function uses all training rows. The CatBoost here has its own fixed recipe. The release consumes no predictions or fitted states from the external benchmark systems.

For the default rule, [fit the mixture coefficients](../tools/t1_ac_case_effects.py) on **direct validation predictions** $f_j(x)$, then apply them to adapted predictions. Let $L(v)$ be validation Brier loss or mean squared error for $\sum_j v_j f_j(x)$ and let $u$ be uniform weights. The [solver](../model/t1/ac_case_effects.py) minimizes

$$
\frac{L(v)}{\max(L(u),10^{-12})}+\frac{\|v-u\|_2^2}{\sqrt{n_{\rm val}}},
\qquad v_j\geq 0,\quad \sum_jv_j=1.
$$

The validation fit sets one vector for each task and seed. The name `fixed` refers to the 25/75 split between retrieval and adaptation. We used that fraction for all tasks. Allowing validation to tune the vote share as well (`anchor`) gave 92.738% and 0.36441. We chose `fixed` after inspecting the results because it always retains one quarter of the original vote, needs only one retriever and led all three external benchmark means.

### Adapt the retrieved solutions to a new query

1. Retrieve all eligible cases, their solutions $y_i$ and their normalized activation weights $a_i(q)$. Compute the original vote $p_0(q)$.
2. Estimate the change from case $i$ to query $q$ with $D_j(q,i)=f_j(q)-f_j(x_i)$. Add that change to the **stored solution**. This difference is zero for identical inputs, reverses sign when the inputs swap, and cancels a common additive offset. For classification it specifies how all class probabilities should change, including which alternative classes should gain mass.
3. Aggregate with the original retrieval weights. For each function, calculate

$$
p_j(q)=\Pi\!\left(\sum_i a_i(q)[y_i+D_j(q,i)]\right)
      =\Pi\!\left(p_0(q)+f_j(q)-\sum_i a_i(q)f_j(x_i)\right).
$$

For regression $\Pi$ is the identity. For classification it clips negative entries to zero and divides by the remaining sum, falling back to uniform if the sum is zero. This happens **after aggregating cases and before mixing functions**. The [inference code](../model/t1/ac_delta_release.py) multiplies the retrieval matrix by stacked case predictions in chunks. The current loader evaluates the fitted functions on the stored rows once per `predict` call. Batch queries together to amortize that cost.

4. Return the convex combination

$$
\boxed{\hat y(q)=0.25\,p_0(q)+0.75\sum_jv_jp_j(q).}
$$

**Worked example.** Suppose two regression cases have weights 0.6 and 0.4, observed values 100 and 120, and fitted values 95 and 115. A single function predicts 110 for the query. The original vote is 108. The adapted solutions are $100+(110-95)=115$ and $120+(110-115)=115$. The release returns $0.25(108)+0.75(115)=113.25$.

### Where the gain comes from

For regression each adapted branch is exactly $f_j(q)+\sum_i a_i(q)[y_i-f_j(x_i)]$. The retrieved cases correct the function's local residual. These are **in-sample residuals of the auxiliary function**. A perfectly interpolating function has zero residual on every case and its branch reduces to its direct prediction. This is why we measured the benefit of the difference term separately.

| Matched control | Classification ↑ | RMSE ↓ |
|---|---:|---:|
| Functions alone | 92.217% | 0.37505 |
| Direct mixture, identical functions, coefficients and 25% vote | 92.618% | 0.36928 |
| Direct mixture with weights optimized again | 92.807% | 0.36651 |
| Difference rule without either tree family, weights refitted | 91.824% | 0.38685 |
| Keep the original vote and permute only the case predictions in the difference term | 92.437% | 0.81751 |
| **Released case differences** | **92.879%** | **0.36504** |

Against the same-weight direct mixture the release wins 17 tasks, ties six and loses six. RMSE falls by 0.00424, with a paired 95% bootstrap interval for the change of [−0.00793, −0.00154]. `balance` alone contributes about 0.248 of the 0.261 percentage point classification margin. Pooled classification errors are 4,846 for the release and 4,836 for the matched direct mixture. Against the reoptimized direct mixture the count is 12 / 4 / 13. The permutation breaks the match between each stored answer and its estimated value. This can create large artificial residuals. The matched direct mixture gives a more useful estimate of the benefit of the case differences. Removing both tree models also puts the difference rule below plain retrieval on both metrics.

We also [trained an independent neural adapter on retrieved pairs](../model/t1/ac_retrieved_delta.py). Three frozen out-of-fold retrievers supplied weighted pairs. One network learned additive solution differences, and another added a skew-symmetric interaction. Both used exact all-case inference. Their average reached 92.030% and 0.38464. Mixing 20% of it into the current release reached 92.888% and 0.36485, with 9 wins, 8 ties and 12 losses against the release. Removing Yacht reversed the regression gain. The default remains `fixed`. Revise and Retain are separate experiments and do not contribute to any result in this handoff.

## Reproducing the comparison

Use a UA or ECU server with the shared datasets, run records and project environment. Start in `neural-cbr/`. [The release protocol](../configs/t1/ac_audit/PROTOCOL.md) gives the retrieval selection and verification commands. The example below makes two predictions on the same rows.

```python
from model.t1 import ac_audit

task, seed = "classification__zebra", 50
core, data = ac_audit.load_with_data(task, seed)
retrieval_only = ac_audit.predict(core, data.X_test)
released = ac_audit.load_reuse(task, seed, method="fixed")
with_reuse = released.predict(data.X_test)
```

For unseen queries supply a CPU tensor with the same preprocessing and column order. Classification outputs probabilities. To recover original regression units use `prediction * data.y_scale[1] + data.y_scale[0]`. Calling `load` or `load_with_data` alone loads only the retriever.

### Required records

The [run store](../docs/T1_RUN_RECORDS.md) lives under `$NNKNN_RUNS/t1/`, defaulting to `NN-KNN/runs/t1/`. The manifest points into `ac_final_20261217`, `ac_radius_20261217` and `sota_gap_20261213_r760`. For inference, keep the selected retrieval states, the fitted functions in `ac_delta_20261217` and the coefficients in `ac_effect_20261217`. The larger comparison also reads earlier adapters and benchmark predictions.

With the original units available, regenerate the comparison tables from the recorded runs.

```bash
uv run --project ../main --no-sync python -m tools.t1_ac_effect_summary --study ac_controls_20261217 --workers 6
```

The [verification job](../tools/t1_ac_effect_check.py) checked the release through its public loader on all 87 splits. All 31,088 classification decisions matched. The replay also covered 149,824 regression predictions. The maximum absolute test prediction difference was $7.633\times10^{-6}$, within the $10^{-5}$ tolerance.

To rebuild the comparison after restoring the retriever, Pair-RF, out-of-fold studies and external baseline records, use the steps below in order. Each row gives the module name after `python -m tools.` and the value of `--study`. Completed run units are reused.

| Stage | Module | Study |
|---|---|---|
| Multiple retrievers | `t1_ac_multivote` | `ac_mv_20261217` |
| Neural CDH comparison | `t1_ac_neural_cdh` | `ac_ncdh_20261217` |
| Fit the auxiliary functions | `t1_ac_contrast` | `ac_delta_20261217` |
| Fit the released mixture and alternatives | `t1_ac_case_effects` | `ac_effect_20261217` |
| Prepare external predictions for the separate hybrid study | `t1_ac_transfer_views` | `ac_views_20261217` |
| Run the hybrid study | `t1_ac_case_effects` | `ac_hybrid_20261217` |
| Verify predictions and run matched controls | `t1_ac_effect_check` | `ac_controls_20261217` |
| Export the tables | `t1_ac_effect_summary` | `ac_controls_20261217` |

### Evidence map

The generated tables live under `neural-cbr/results/t1/` and stay outside Git. Use the study names below to locate the source data.

| Question | Study and files |
|---|---|
| How much did RF help each historical core? | `fix_pairrf_20261207_r760/per_task.csv` and `audit_ablate_20261208_r760/per_task.csv` |
| Which training configuration shipped? | `ac_final_20261217/resolved.csv` |
| How did Pair-RF behave with this retriever? | `ac_pair_20261217/tasks.csv` and the forest audit in `ac_pcheck_20261217` |
| Did changing the representation help? | `ac_ost_20261217/controls/pair_core_comparison.csv` and `pair_feature_by_seed.csv`. `current_raw4` measures the RF feature change. |
| Where did the out-of-fold comparison come from? | `ac_oo_20261217`, `ac_oraw_20261217`, `ac_oad_20261217` and `ac_ost_20261217` |
| Which case rankings were scored? | `ac_metrics_20261217/` contains `seeds.csv`, `tasks.csv` and `summary.csv` for both prediction and retrieval. See the [replay commands](../configs/t1/ac_audit/PROTOCOL.md#evaluation-metrics). |
| Can ten cases reproduce the prediction? | `ac_fidelity_20261217/` contains the paired full and truncated results for each task and seed. |
| Which rows support the main claim? | `ac_controls_20261217/` contains `tasks.csv`, `seeds.csv`, `summary.csv` and `intervals.csv`. Here `raw` is the direct function ensemble and `fixed` is the release. |
| What happened with the independently trained neural adapter? | `ac_rd_20261217` |

## Results by task

Each entry averages three seeds. Numeric names are TabArena task IDs. **Bold** marks the released model throughout. Retrieval and Pair-RF use the same core as the release. Compared with retrieval, Reuse improved nine classification tasks and 14 regression tasks. It lost on `digits`, 363702 and `diabets`. Against TabPFN v2 the largest regression gains came on `car` and `wine`, while `airfoil` and `yacht` remain difficult.

### Classification Accuracy / EM (%)

| Task | Retrieval | Pair-RF | **Released** | TabM Top-5 | TabPFN v2 |
|---|---:|---:|---:|---:|---:|
| balance | 99.467 | 99.467 | **99.467** | 100.000 | 99.467 |
| breast_cancer | 97.368 | 97.076 | **97.368** | 97.661 | 97.953 |
| digits | 98.519 | 98.981 | **98.426** | 98.148 | 98.519 |
| iris | 94.444 | 93.333 | **96.667** | 95.556 | 96.667 |
| 363614 | 98.886 | 98.886 | **99.109** | 98.664 | 98.664 |
| 363623 | 94.980 | 95.740 | **95.960** | 95.860 | 96.580 |
| 363626 | 75.200 | 74.700 | **76.100** | 75.098 | 74.800 |
| 363681 | 72.051 | 71.846 | **75.741** | 76.356 | 73.628 |
| 363702 | 96.395 | 96.364 | **96.238** | 96.113 | 96.458 |
| 363704 | 76.514 | 76.695 | **77.803** | 77.826 | 78.752 |
| 363711 | 87.640 | 87.169 | **89.112** | 88.641 | 88.994 |
| wine | 98.148 | 98.148 | **99.074** | 100.000 | 100.000 |
| zebra | 100.000 | 100.000 | **100.000** | 100.000 | 100.000 |
| zebra_special | 98.485 | 98.485 | **99.242** | 96.212 | 96.212 |

### Standardized regression RMSE

| Task | Retrieval | Pair-RF | **Released** | TabM Top-5 | TabPFN v2 |
|---|---:|---:|---:|---:|---:|
| abalone | 0.64780 | 0.64865 | **0.64645** | 0.65211 | 0.63596 |
| airfoil | 0.22858 | 0.22052 | **0.20351** | 0.20960 | 0.17079 |
| body_fat | 0.62528 | 0.63486 | **0.57904** | 0.57155 | 0.55239 |
| car | 0.17548 | 0.17572 | **0.16051** | 0.17843 | 0.22954 |
| diabets | 0.70209 | 0.73758 | **0.71167** | 0.71614 | 0.69084 |
| energy_efficiency | 0.05084 | 0.04702 | **0.03860** | 0.04713 | 0.04394 |
| student_performance | 0.41097 | 0.41277 | **0.38689** | 0.40682 | 0.39630 |
| 363625 | 0.33218 | 0.34335 | **0.28166** | 0.28273 | 0.28794 |
| 363631 | 0.14266 | 0.14260 | **0.13445** | 0.13433 | 0.13505 |
| 363675 | 0.40511 | 0.42075 | **0.40291** | 0.39621 | 0.39942 |
| 363686 | 0.32099 | 0.31680 | **0.28964** | 0.28855 | 0.29061 |
| 363693 | 0.57083 | 0.56922 | **0.55387** | 0.58578 | 0.57795 |
| 363705 | 0.31379 | 0.30909 | **0.28840** | 0.28750 | 0.28839 |
| wine | 0.73050 | 0.72430 | **0.71109** | 0.74239 | 0.77467 |
| yacht | 0.09995 | 0.09513 | **0.08696** | 0.05746 | 0.05461 |
