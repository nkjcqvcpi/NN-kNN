# Does NN-CDH need retrieval?

Both fitted NN-CDH variants lost accuracy or increased RMSE on **all 29 tasks** when each query received another query's neighborhood. Retraining the same architecture with only the query closed much of the gap on the 12 classification tasks outside Zebra. Retrieval helped more consistently on regression. The [released AC-Audit model](2026-12-17-ac-audit-handoff.md) continues to use its separate case-difference method.

## What the network can infer

The [pair architecture](../model/nn_cdh.py#L168) takes the source features and the difference between query and source. Their sum recovers the query. A residual of the form $f(q)-f(x_i)$ gives

$$
\hat y(q) = f(q) + \sum_i w_i(q) [y_i-f(x_i)]
$$

before any score transformation, for weights that sum to one. An interpolating function can cancel the case terms. Antisymmetry and a zero self-difference both allow that solution. The [aggregate model](../model/t1/ac_neural_cdh.py#L38) receives the difference from the weighted center and a vote. This removes the explicit sum that recovers the query. If the center varies little, the difference can still convey most of the query. Neither argument identifies the actual function learned by the network.

## Interventions and retraining

We reused the existing three-fold out-of-fold AC-Audit contexts and the saved aggregate and interaction networks. We trained the [historical per-case networks](../model/t1/reuse_variants.py#L81) on the same standardized inputs and top ten cases. This tests the architecture under the current protocol. Historical experiments used other training settings. The new pair loss adds the mean squared solution-difference error over positive-weight pairs to the final query cross-entropy or squared error. Early stopping uses validation loss.

- **Mismatched** preserves the input query and cyclically permutes complete neighborhoods in a random order with no fixed points. All offsets are recomputed. **Common** repeats one validation neighborhood for the whole test set. We average scores from five such trials. Neither uses donor query labels. These interventions can shift the input distribution.
- **Query-only** retrains each architecture with a constant zero source, a uniform class vector or zero continuous solution and constant support statistics. The offset equals the query. Architecture, optimizer, objective and validation schedule match the corresponding retrieved arm. This estimates how well the architecture can work independently. **Random** retrains with ten uniform references per query, sampled without replacement and outside the query's fold during training.
- **Aggregate** uses the top-ten vote. **Interaction** includes the all-case vote, spread, feature and solution associations and support statistics. Both are measured before shrinkage or fallback. The earlier validation selector used the original vote on 26 of 87 splits.

| Arm | Accuracy / EM | Without both Zebra tasks | RMSE | MAE | R² |
|---|---:|---:|---:|---:|---:|
| Pair | 91.645% | 90.378% | 0.40319 | 0.27048 | 0.78192 |
| Pair, mismatched | 59.592% | 60.433% | 1.01206 | 0.72545 | −0.08697 |
| Pair, query-only | 84.515% | 90.141% | 0.44839 | 0.31152 | 0.75295 |
| Aggregate | 91.659% | 90.395% | 0.39876 | 0.26794 | 0.79049 |
| Aggregate, query-only | 84.432% | 89.792% | 0.46236 | 0.32667 | 0.74809 |
| Interaction | 92.039% | 90.839% | 0.38024 | 0.25517 | 0.80768 |
| Interaction, query-only | 83.829% | 90.414% | 0.44733 | 0.31491 | 0.76333 |

The pair network with a common neighborhood achieved 58.277% and 0.97889 RMSE. Random references during both training and inference gave 83.674% and 0.49136. Mismatching the existing aggregate model yielded 51.978% and 1.23784.

On the 12 non-Zebra classification tasks the paired advantage over query-only retraining was 0.237 percentage points for the pair network (95% interval −0.532 to +1.015), 0.603 for aggregate (−0.289 to +1.552) and 0.425 for interaction (−0.614 to +1.443). The pair network had six wins, one tie and five losses. These intervals leave room for gains or losses. On Zebra and Zebra Special the pair network achieved 100.00% and 98.48%. Keeping the same cases but using equal weights reduced these to 63.64% and 32.58%. The query-only controls scored 53.03% and 48.48%.

On regression the pair network beat its query-only control on 11 of 15 tasks. RMSE fell by 0.04520 (95% interval for the reduction 0.01526 to 0.07719). Direct top-ten voting gave 0.45007. The all-case vote reached 0.38380, showing the cost of truncation.

## Restricting adaptation to case solutions

The [restricted adapter](../model/t1/ac_case_only.py) uses query-relative geometry to combine retrieved solutions. It transfers observed changes between pairs of cases to a third anchor and fits [local linear and Matérn kernel estimates](../model/t1/ac_local_transfer.py) with signed coefficients summing to one. Validation fits one shared convex mixture of these estimates and the top-64 vote. It has no independent query predictor. Constant solutions reproduce the constant, and a class absent from the supported cases must receive zero probability.

| Method | Accuracy / EM | Without both Zebra tasks | RMSE |
|---|---:|---:|---:|
| Euclidean order with equal weights and local adaptation | 83.115% | 87.687% | 0.45036 |
| AC-Audit order with equal weights and local adaptation | 87.344% | 90.096% | 0.40133 |
| AC-Audit top-64 vote | 91.582% | 90.305% | 0.40269 |
| AC-Audit top-64 local adaptation | 91.679% | 90.418% | 0.39122 |
| Same mixture, shuffled training solutions | 53.500% | 54.777% | 1.10587 |
| All-case vote | 92.007% | 90.801% | 0.38380 |
| Local adaptation with the all-case vote available | 92.114% | 90.926% | 0.38012 |
| Independent functions from the release | 92.217% | 90.983% | 0.37505 |
| Released AC-Audit with case differences | 92.879% | 91.755% | 0.36504 |

Each retrieval control refits its mixture on validation. Equal weighting retains the ranking used by branches with shorter cutoffs. The true class had no positive-weight representative in the top 64 for 2,095 of 31,088 classification rows. Tasks 363681 and 363704 accounted for 2,023 of those misses. Including the all-case vote reduced the accuracy gap to the release. The strict design remains an experimental control.

## Reproduction

Use the project's shared environment and the recorded release inputs, including `ac_oad_20261217`, `ac_ncdh_20261217` and `ac_effect_20261217`. The four new studies each contain 87 verified units. Training and evaluation were distributed across r760, t2, q-lab, xps8960 and g234. A plan file contains a list of task and seed pairs. Omit it on a host with all input units to read or compute the full set. The probe tools accept `--source-root` for a separate read-only input tree.

```bash
python -m tools.t1_ac_cdh_pair_probe --study ac_cdh_pair_20261218
python -m tools.t1_ac_cdh_probe --study ac_cdh_probe_20261218
python -m tools.t1_ac_neighborhood --study ac_neighbors_20261218
python -m tools.t1_ac_case_only --study ac_case_20261218
python -m tools.t1_ac_case_summary --study ac_cdh_pair_20261218 --role pair
python -m tools.t1_ac_case_summary --study ac_cdh_probe_20261218 --role probe
python -m tools.t1_ac_case_summary --study ac_case_20261218 --role cases
```

Read the generated `tasks.csv`, `seeds.csv`, `diagnostics.csv`, `summary.csv` and `paired.csv` in each study under `results/t1/`. The summaries check split identity, targets and base predictions against the release. We average seeds 50–52 within tasks, then average tasks equally within each type. Accuracy equals EM for these single-label tasks. RMSE and MAE use reference training target standard deviations. R² is calculated per split. The exploratory intervals use 20,000 paired task bootstrap draws without adjustment for multiple comparisons. The tasks informed multiple design rounds. These results evaluate final predictions only.
