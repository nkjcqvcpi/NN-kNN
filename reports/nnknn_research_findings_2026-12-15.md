# NN-kNN research findings

15 December 2026

**AC-Audit** (`ac_audit`) is our name for the audited all-case NN-kNN with ID-only leave-one-out. It uses positive normalized feature weights, case-specific mixing, all-case softmax and a centered case-bias penalty. Classification uses log-space loss. Regression uses the audited locality penalty. The existing implementation and run records use `nnknn_aa_all_i`. The name refers to the model, independent of the tuning grid or prediction averaging.

## 1. Allow zero-distance neighbors from distinct cases

**Decision.** During leave-one-out training, use the stable case ID to exclude the query itself. A different case remains eligible even at zero or near-zero learned distance. This supersedes the [December 3 audit's recommendation](nnknn_math_technical_audit_2026-12-03.md#leave-one-out-during-training) to also exclude every case with distance below `1e-8`. Other retrieval filters still apply.

### Why a perfect match can be useful

Consider a Zebra-style problem where only the horizontal coordinate determines the stripe. Suppose the encoder learns `f(x, y) = x` and measures distance by the absolute difference between encoded values. This example is illustrative.

| Stored case | Coordinates | Distance from query A | Previous rule | New rule |
| --- | --- | ---: | --- | --- |
| A, the query itself | (20, 15) | 0 | Excluded | Excluded |
| B, another observation in the same stripe | (20, 85) | 0 | Excluded | Eligible |
| C, an observation in another stripe | (30, 15) | 10 | Eligible | Eligible |

The old rule removes B precisely when the encoder learns to ignore the irrelevant coordinate. That leaves C as the only voter. Stable IDs also handle the reverse situation. If dropout gives A two different representations, the ID still prevents A from voting for its own label.

Negative feature weights can make distance terms cancel and produce a spurious zero after clipping. The audited `acft` model uses positive weights, while the [shared feature-weight layer](../model/nnknn_model.py#L138) still permits negative values. Either way, distinct cases can share an embedding. We should track suspicious matches separately from the decision to exclude the query.

### What the experiments support

The [December 15 ablations][ablation] tested the cutoff in two settings across 29 tasks. Error ratios below 1 favor the first model. Each task contributes equally to the geometric mean. For classification, the audit added half a mistake to each error count so the ratio stayed defined even for a perfect score. For regression, it used root mean squared error on standardized targets.

| Change tested | Comparison | Wins / ties / losses | Error ratio | Holm-adjusted p |
| --- | --- | ---: | ---: | ---: |
| Add the cutoff to the original all-case model | `idd` vs `ac` | 9 / 10 / 10 | 1.040 | 0.601 |
| Remove the cutoff with the other audit changes in place | `all_i` vs `all` | 8 / 18 / 3 | 0.995 | 0.456 |

Neither comparison detected an accuracy benefit from the cutoff. With the cutoff added to `ac`, the [mean share of test queries][matches] whose top neighbor had different inputs but distance below `1e-8` rose from 10.53% to 19.15%.

**The reason for the change is to preserve legitimate matches.** These earlier experiments do not establish an accuracy gain from the new code.

The [core training rule](../docs/NNKNN_CORE.md#L91) changed in `b31f1ad`. The [regression test](../tests/test_core_runs.py#L211) checks that distinct cases at distances 0 and `1e-9` can both receive weight. The published Table 1 path without IDs retains its historical distance check. Audits can still request it with `exclude_identical=True`.

## 2. Retest `ac` under the same conditions as `be`

**Open question.** How much of the reported 29.9% reduction in error would remain if both models had the same opportunity to select and average configurations? The December results show how the two pipelines performed as run. They leave the size of the architectural improvement uncertain.

The [evaluation protocol][protocol] shows that both models had 32 candidate configurations. The difference was how the [final comparison][evaluation] used them.

| Evaluation choice | Recorded `ac` | `be_eval_top5` |
| --- | --- | --- |
| Configuration selection | One winner per task, chosen earlier on development seeds | Rank 32 candidates separately for each evaluation seed |
| Early stopping | All validation rows | First half of the validation rows |
| Prediction | One configuration | Average of the five highest-ranked configurations |

**Proposed retest.** Keep the recorded results as a reference and run a matched comparison.

1. **Compare like with like.** Use the same 29 tasks, splits, seeds (50–52), 32 candidates per model, epoch limit (300) and patience (40). Apply the same validation split, early stopping and ranking rules to both models. Keep test labels out of selection.
2. **Separate model choice from averaging.** Compare each model's best single configuration, then compare the two top-five averages. Report per-seed results and aggregate error ratios with and without the Zebra tasks.
3. **Investigate the historical gap separately.** Start with Zebra. Compare the published NN-kNN gate and the all-case softmax on identical folds with validation-only stopping. Test a temperature of 0.1 in a separate sensitivity analysis so the original 32-candidate comparison stays intact.

The gap with the published results motivates this retest. Whether the current protocol understates `ac` performance, and by how much, remains unresolved.

## 3. The two Zebra tasks account for nearly all of the 2.4% gap

In the [retrieval-only experiment][audit], `ac` was the original all-case model. The `acft` variant used positive feature weights, a revised classification loss, the additional distance cutoff and a newly selected temperature.

| Tasks | `acft` / `ac` error ratio | Relative change in error | Holm-adjusted p |
| --- | ---: | ---: | ---: |
| All 29 | 1.024 | +2.4% | 0.517 |
| 27 excluding both Zebra tasks | 1.001 | +0.1% | 1.000 |
| 15 regression tasks alone | 1.034 | +3.4% | 0.214 |

Zebra (a) and (b) have only 22 and 44 test cases per split, yet each carries the same weight as a larger task. Removing both nearly eliminates the aggregate gap. The regression results still lean toward `ac`. The comparison cannot isolate the effect of the distance cutoff because `acft` changed several settings together.

## 4. Zebra accuracy varied sharply across models and seeds

| Model and evaluation | Zebra (a) accuracy | Zebra (b) accuracy |
| --- | ---: | ---: |
| [IJCAI-25, Table 2](../papers%20and%20presentations/IJCAI_25_nn_knn.pdf#page=5), w = 4, k = 5 | 98.2% | 93.2% |
| [November all-case search][temperature], seeds 30–32 | 60.6% | 78.0% |
| [December `ac`][zebra], three evaluation seeds | 66.67% | 61.36% |
| [December `be_eval_top5`][zebra], same three seeds | 100.00% | 98.48% |

December's `ac` fell about 32 percentage points below the published accuracy on each Zebra task. Against the November all-case results, it scored higher on (a) and lower on (b). The November and December runs used different seeds and training budgets. The paper used a sigmoid gate and ten-fold cross-validation. December's `ac` used an all-case softmax and 60/20/20 train, validation and test splits.

The [seed-level diagnosis][diagnosis] found Zebra (a) errors of 54.5%, 0% and 45.5% for `ac` on seeds 50–52. On the last seed, `ac` predicted one class for every test case. **These failures occurred with ID-only exclusion already in place.**

The [original all-case grid][ac-grid] started at 0.25. The recorded `ac` configurations used [1.0 for Zebra (a)][ac-a] and [0.25 for Zebra (b)][ac-b]. In a [separate November experiment][temperature], a temperature of 0.1 gave zero error on Zebra (a). A lower temperature gives closer cases more influence, which may help distinguish adjacent stripes. The December `acft` grids for [Zebra (a)][grid-a] and [Zebra (b)][grid-b] also omitted 0.1.

For the temperature check, hold the leave-one-out rule fixed first. Then repeat with the distance cutoff on identical splits. Report per-seed errors and predicted class counts so a run that always predicts the same class is easy to spot.

The [Zebra retest in Section 9](#9-zebra-retest-with-ac-audit) found that the learning rate mattered at low temperature. The matched cutoff check gave identical predictions.

## 5. How the retrieval model progressed from `ac` to `be`

The [main sequence of experiments][model-line] followed four steps. The `acft` audit was a separate comparison.

| Model | What changed |
| --- | --- |
| `ac` | All eligible cases vote using learned feature weights and case biases. |
| `wide` | Periodic numeric features and a wider neural network map cases into a space where distance is Euclidean. |
| `wide2` | Training and evaluation choices were aligned more closely with ModernNCA. |
| `be` | Eight or sixteen members share the encoder weights. Each scales the inputs differently, and their label votes are averaged. |

On 16 development tasks, [`be` beat `wide2`][reuse] on 12, tied on two and lost on two. Its geometric mean error ratio was 0.8686. As retrieval improved, the random-forest correction trained on pairs of cases helped less. It reduced error by 10.3% on `ac` and increased it by 3.3% on `be`.

In the [final evaluation][evaluation], `be_eval_top5` beat the recorded `ac` baseline on 26 of 29 tasks, with a geometric mean error ratio of 0.7008. The matched retest in Section 2 would help separate the effect of the architecture from the effects of configuration selection, early stopping and averaging.

## 6. Glocal feature weights and the TabM-style ensemble

**Observation.** Both approaches learn several ways to emphasize features while sharing model parameters. The key difference is when they combine those views of a case.

| Model | What was counted | Observed counts |
| --- | --- | --- |
| `ac` | Shared glocal feature weight sets | 1 set on 8 of 29 tasks (27.6%), 4 sets on 21 (72.4%) |
| `acft` | Shared glocal feature weight sets | Same count as `ac` on all 29 tasks, including 4 on both Zebra tasks |
| `be` | Members inside one trained model | 8 members in 16 configurations, 16 members in the other 16 |
| `be_eval_top5` | Configurations averaged at evaluation | 5 selected from 32, each with 8 or 16 members |

The [original grid][ac-grid] offered only 1 and 4 sets. The [audit configurations][audit-configs] show that `acft` inherited each task's `glocal_fw_set_num` from `ac` when temperature was reselected. The [`be` counts][be-configs] describe the 32 candidates. They do not tell us how often each size reached the top five.

**Glocal weighting combines patterns before retrieval.** For stored case $i$, the model combines $S$ shared patterns $F_s$ using case-specific coefficients $g_{is}$ to obtain one vector $W_i = \sum_{s=1}^{S} g_{is} F_s$. Here the symbols denote the effective patterns and coefficients after the model's transformations. [`ac` uses LeakyReLU][ac-weights], while [`acft` uses positive normalized patterns and softmax coefficients][acft-weights]. Each query gets one distance per case and one weighted label vote.

**The [TabM-style ensemble][be-members] combines predictions after retrieval.** Each member scales the encoder input after the periodic embeddings. The members share the encoder, but each computes its own distances, attention weights and prediction. The model averages their predictions. Four glocal sets still produce one vote, whereas eight ensemble members produce eight votes.

## 7. Proposed experiment — increase the number of glocal weight sets

Does a single retrieval benefit from more shared patterns? Compare **1, 4, 8, 16 and 32 sets** with the current case-specific mixing rule. Keep the encoder, leave-one-out rule, splits, seeds and tuning budget fixed across counts. Use the same temperature grid for each count and select on validation data.

The selected configuration used the largest available count, four sets, on 21 of 29 tasks. This makes larger counts worth testing, although the existing results cannot establish whether they will help.

## 8. Proposed experiment — give each glocal weight set its own vote

At the same pattern count, compare two ways to combine the patterns.

1. **Mix before retrieval.** Learn one mixture per stored case, then compute one set of neighbor weights as in `acft`.
2. **Average after retrieval.** Use each pattern separately to compute distances and a weighted label prediction over the same cases. Average those predictions, keeping the encoder shared.

Start with 8 and 16 patterns to match the member counts in `be`. Include a one-pattern check, where both procedures should agree with identical parameters. Also compare against a uniform mixture before retrieval to separate the effect of averaging later from the loss of case-specific mixing.

Compare single configurations first, without top-five averaging. Report paired test errors, results with and without Zebra, and training and inference cost. These two experiments would test whether additional glocal patterns help and whether separate votes add further value. The existing `be` results leave both questions open.

## 9. Zebra retest with AC-Audit

**The best single model selected on validation data matched the recorded `be_eval_top5` accuracy on both Zebra tasks.** The same selection procedure repeated those scores on three additional seeds. The two models used different validation protocols, so this result only addresses Zebra. The matched 29-task comparison in Section 2 remains open.

| Model or procedure | Zebra (a), seeds 50–52 | Zebra (b), seeds 50–52 | Zebra (a), seeds 53–55 | Zebra (b), seeds 53–55 |
| --- | ---: | ---: | ---: | ---: |
| Recorded `ac` | 66.67% | 61.36% | — | — |
| Recorded `be_eval_top5` | 100.00% | 98.48% | — | — |
| Audited ID-only model, original audit settings | 78.79% | 68.18% | 62.12% | 68.94% |
| Audited ID-only model, validation winner | **100.00%** | **98.48%** | **100.00%** | **98.48%** |
| Audited ID-only model, mean of top five | 100.00% | 96.97% | 100.00% | 99.24% |

The single winners made **0 errors in 132 predictions** on (a) and **4 in 264** on (b). In seed order 50–55, the error counts on (b) were 0, 2, 0, 1, 1 and 0. The five-model average made five errors on (b) across the same six seeds.

### What changed the outcome

- **Learning rate at low temperature.** With four sets and temperature 0.05, increasing the case and glocal learning rates together from 0.01 to 0.05 raised accuracy from 68.18% to 89.39% on (a) and from 69.70% to 97.35% on (b) across six seeds. The bias penalty stayed fixed. At the lower rate, validation selected epoch 1 on five of the six (b) runs. At the higher rate, the selected epochs ranged from 71 to 278. Lowering temperature alone was unreliable.
- **Feature weights.** All 12 validation winners used **four sets and temperature 0.05**. The selected learning rate was 0.05 or 0.1. Holding temperature and learning rate at 0.05 and the centered bias penalty at 100, Zebra (b) accuracy was 95.08% with 4 sets, 92.42% with 16 and 90.53% with 32. The mean share of feature weight on the coordinate defining the stripe fell from about 81% to 76% to 72%. This diagnostic used the generator's known axes only after training. These sets were mixed before retrieval. The independent votes in Section 8 remain untested.
- **Zero-distance neighbors.** For each winner, a paired training run restored the old distance cutoff with all other settings fixed. It excluded zero additional training pairs in all 12 runs. All test probabilities were identical. The ID-only rule preserves valid matches, but it did not explain the Zebra recovery.

### How to reproduce the check

Study `zq15` used the existing `nnknn_aa_all_i` family on the `neural-cbr` branch. It uses the full classification audit settings with ID-only leave-one-out, positive normalized glocal weights, all-case softmax, log-space loss and a centered case-bias penalty. The original audit settings used four sets, temperature 0.25, learning rate 0.01 and penalty 1 for (a) or 10 for (b).

The exploratory search used raw standardized inputs, 60/20/20 splits, 300 epochs maximum and patience 40. The grid grew during validation checks, including development seeds 20–21. For each task and seed, the final 32 candidates were ranked by validation errors, then validation log loss and declared order. Early stopping and ranking used the same validation rows. The test scores were read only after selection. Seeds 53–55 used the fixed procedure after the first comparison. Each seed changes both the generated examples and the split.

The run used the local Windows CPU because r760 was unavailable. From the `neural-cbr` worktree, run the first command for each task (`zebra`, `zebra_special`) and each seed (50–55). The second reads the saved predictions for both tasks. Completed fits are reused.

```sh
uv run --project ../main --no-sync python tools/t1_zebra_quick.py --study zq15 --task zebra --seed 50 --evaluate
uv run --project ../main --no-sync python tools/t1_zebra_quick.py --study zq15 --summary 50 51 52 53 54 55
```

## 10. AC-Audit on Wine and Yacht

**AC-Audit improved Yacht regression after tuning. Wine gave mixed results.** We chose these two tasks because [recorded AC trailed BE on both][wy-reference]. We ran AC again with the same search as AC-Audit to measure how much of the improvement was also available to the original model.

### Six-seed results

Each cell shows test errors for Wine or mean standardized RMSE for Yacht. Lower is better. The reference rows use each model's earlier settings, rerun locally on all six seeds.

| Search or selection rule | Wine, AC | Wine, AC-Audit | Yacht, AC | Yacht, AC-Audit |
| --- | ---: | ---: | ---: | ---: |
| Reference configuration | 7 / 216 | 6 / 216 | 0.14751 | 0.16792 |
| Tune learning rate and set count only, temperature 0.5 | 6 / 216 | **5 / 216** | 0.10069 | 0.14105 |
| Broader search restricted to one glocal set | 7 / 216 | 10 / 216 | 0.09425 | 0.08332 |
| Broader search, single validation winner | 6 / 216 | 10 / 216 | 0.09566 | 0.08412 |
| Broader search, average of five validation winners | **4 / 216** | 7 / 216 | **0.09226** | **0.07858** |

**Yacht.** Averaging five AC-Audit models reduced RMSE by 46.7% relative to the AC reference and by 14.8% relative to equally tuned AC. The latter comparison favored AC-Audit on four of six seeds. Seed 54 contributed 58% of the total difference. Excluding it reduced the advantage to 9.5%.

Every single AC-Audit winner used learning rate 0.1. Five of six used an MLP encoder and four glocal sets. Allowing more sets gave no clear gain over the one-set search. With raw inputs and temperature fixed at 0.5, searching just the learning rate and number of sets yielded 0.14105. The broader search allowed both the representation and temperature to change, so we cannot assign the improvement to either change alone.

**Wine.** AC-Audit's best observed rule kept the MLP and temperature 0.5, then searched learning rate and set count. It made five mistakes, one more than AC's top-five average. The broader AC-Audit search found a model with perfect validation accuracy on five of six splits but made ten test errors overall. A 36-row validation set gives very little information for choosing among 37 settings. This makes the result sensitive to which examples land in validation.

### Did the result repeat?

| Test | Seeds 50–52 | Additional seeds 53–55 |
| --- | ---: | ---: |
| Wine, AC top five | 1 / 108 | 3 / 108 |
| Wine, AC-Audit top five | 2 / 108 | 5 / 108 |
| Yacht, AC top five | 0.08545 | 0.09907 |
| Yacht, AC-Audit top five | 0.07444 | 0.08272 |

For context, the recorded BE results on seeds 50–52 were zero errors on Wine and 0.0789 RMSE on Yacht. BE used a different validation protocol. Its results are a historical reference only. These exploratory tests cover two selected datasets and do not establish superiority across the benchmark.

### What was held constant

Study `wy15` used the original evaluation seeds 50–52, then repeated the search on seeds 53–55. Both models used the same 60/20/20 splits, train-only standardization, candidate settings, 300-epoch limit and patience of 40. For each task and seed we ranked candidates by validation error, breaking ties by validation loss. We used the same validation rows for early stopping and selection. Test scoring used saved models after selection. Wine scores count test mistakes. Yacht scores average the per-seed RMSE in units of the training target standard deviation. The same source rows can recur across seeds.

The grid crossed learning rates 0.01, 0.05 and 0.1 with 1, 4 and 16 glocal sets, temperatures 0.05 and 0.5, and raw inputs or a learned MLP representation. Case and glocal learning rates moved together. The MLP rate was one tenth as large. This gave 36 settings per model on Yacht. Wine included one additional setting from the recorded AC run. AC-Audit retained the audit's centered bias penalty of 10 for Wine and 0.1 for Yacht, plus the audited locality penalty of 0.1 on Yacht. The five-model average used class probabilities for Wine and predicted values for Yacht.

We ran on the local Windows CPU because r760 was unavailable. From the `neural-cbr` worktree, repeat the first two commands for each task (`wine`, `yacht`) and seed (50–55). The summary checks the reported errors against the stored predictions.

```sh
uv run --project ../main --no-sync python tools/t1_ac_search.py --study wy15 --task wine --seed 50 --fit both
uv run --project ../main --no-sync python tools/t1_ac_search.py --study wy15 --task wine --seed 50 --score
uv run --project ../main --no-sync python tools/t1_ac_search.py --study wy15 --summary 50 51 52 53 54 55
```

[wy-reference]: https://github.com/nkjcqvcpi/NN-kNN/blob/f35f82cf84d732afd767dbe85459844e150835e2/reports/2026-12-15-ac-to-be-model-line.md#L864-L894
[audit-configs]: https://github.com/nkjcqvcpi/NN-kNN/tree/f35f82cf84d732afd767dbe85459844e150835e2/configs/t1/allcase_fix_20261206
[be-configs]: https://github.com/nkjcqvcpi/NN-kNN/blob/f35f82cf84d732afd767dbe85459844e150835e2/configs/t1/sota_gap_20261213/stage2/be_eval.json
[ac-weights]: https://github.com/nkjcqvcpi/NN-kNN/blob/f35f82cf84d732afd767dbe85459844e150835e2/reports/2026-12-15-ac-to-be-model-line.md#L158-L179
[acft-weights]: https://github.com/nkjcqvcpi/NN-kNN/blob/f35f82cf84d732afd767dbe85459844e150835e2/reports/NEURAL_CBR_WEEKLY_2026-12-15_SUPPLEMENT.md#L67
[be-members]: https://github.com/nkjcqvcpi/NN-kNN/blob/f35f82cf84d732afd767dbe85459844e150835e2/reports/2026-12-15-ac-to-be-model-line.md#L525-L556
[ablation]: https://github.com/nkjcqvcpi/NN-kNN/blob/f35f82cf84d732afd767dbe85459844e150835e2/reports/NEURAL_CBR_WEEKLY_2026-12-15_SUPPLEMENT.md#L269-L311
[matches]: https://github.com/nkjcqvcpi/NN-kNN/blob/f35f82cf84d732afd767dbe85459844e150835e2/reports/NEURAL_CBR_WEEKLY_2026-12-15_SUPPLEMENT.md#L447-L450
[audit]: https://github.com/nkjcqvcpi/NN-kNN/blob/f35f82cf84d732afd767dbe85459844e150835e2/reports/NEURAL_CBR_WEEKLY_2026-12-15_SUPPLEMENT.md#L111-L134
[zebra]: https://github.com/nkjcqvcpi/NN-kNN/blob/f35f82cf84d732afd767dbe85459844e150835e2/reports/2026-12-15-ac-to-be-model-line.md#L864-L879
[diagnosis]: https://github.com/nkjcqvcpi/NN-kNN/blob/f35f82cf84d732afd767dbe85459844e150835e2/reports/NEURAL_CBR_REPORT_2026-12-08.md#L192-L211
[temperature]: https://github.com/nkjcqvcpi/NN-kNN/blob/f35f82cf84d732afd767dbe85459844e150835e2/reports/NEURAL_CBR_WEEKLY_2026-11-24.md#L226-L252
[ac-grid]: https://github.com/nkjcqvcpi/NN-kNN/blob/f35f82cf84d732afd767dbe85459844e150835e2/configs/t1/review_20261124/grid_allcase.yaml#L67-L86
[ac-a]: https://github.com/nkjcqvcpi/NN-kNN/blob/f35f82cf84d732afd767dbe85459844e150835e2/configs/t1/allcase_fix_20261206/classification__zebra.yaml#L19-L25
[ac-b]: https://github.com/nkjcqvcpi/NN-kNN/blob/f35f82cf84d732afd767dbe85459844e150835e2/configs/t1/allcase_fix_20261206/classification__zebra_special.yaml#L19-L25
[protocol]: https://github.com/nkjcqvcpi/NN-kNN/blob/f35f82cf84d732afd767dbe85459844e150835e2/reports/2026-12-15-ac-to-be-model-line.md#L87-L114
[grid-a]: https://github.com/nkjcqvcpi/NN-kNN/blob/f35f82cf84d732afd767dbe85459844e150835e2/configs/t1/allcase_fix_20261206/classification__zebra__acft.yaml
[grid-b]: https://github.com/nkjcqvcpi/NN-kNN/blob/f35f82cf84d732afd767dbe85459844e150835e2/configs/t1/allcase_fix_20261206/classification__zebra_special__acft.yaml
[model-line]: https://github.com/nkjcqvcpi/NN-kNN/blob/f35f82cf84d732afd767dbe85459844e150835e2/reports/2026-12-15-ac-to-be-model-line.md
[reuse]: https://github.com/nkjcqvcpi/NN-kNN/blob/f35f82cf84d732afd767dbe85459844e150835e2/reports/2026-12-15-ac-to-be-model-line.md#L603-L650
[evaluation]: https://github.com/nkjcqvcpi/NN-kNN/blob/f35f82cf84d732afd767dbe85459844e150835e2/reports/2026-12-15-ac-to-be-model-line.md#L794-L829
