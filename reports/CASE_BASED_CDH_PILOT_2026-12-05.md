# Two-tier NN-kNN case-based CDH pilot

The current CDH uses `pre_topk_mask=False` at both tiers. Each tier normalizes over all eligible cases, and each anchor's correction uses the full eligible adaptation bank. Identity exclusion during training and source-class matching for classification still determine eligibility. The cap on neighbors used to **build** the pair bank controls its size.

## Test results across all eight datasets

Each value is the mean over seeds 40, 41, and 42. Lower is better. Regression RMSE uses the recorded target scale.

Case-based CDH supports regression and classification. For regression, each stored pair contains a signed numeric target difference. The second NN-kNN uses those differences to estimate a correction to the retrieved target. For classification, the pairs store differences between one-hot class vectors.

- In `cb1` and `cb2`, the em dashes are for Wine, Balance Scale, Body Fat, and Energy Efficiency. Those datasets entered the comparison in `cb4`.
- In the local-linear row, the em dashes are for the four classification datasets. This experiment tested a local ridge fit for a scalar regression target difference, so it covered Yacht, Diabetes, Body Fat, and Energy Efficiency.

| Method | Study | How it makes a prediction | Yacht RMSE | Diabetes RMSE | Iris error | Zebra Special error | Wine error | Balance Scale error | Body Fat RMSE | Energy Efficiency RMSE |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full-softmax retrieval only | `cb2`–`cb4` | Uses the first tier's weighted average or class vote. | 0.0903 | 0.7367 | 6.67% | 39.39% | 0.93% | 1.33% | 0.5508 | 0.0576 |
| **Case-based CDH, calibrated** | `cb3`–`cb4` | Averages retrieved target differences and scales the correction by a validation-selected factor from 0 to 1. | 0.0699 | 0.7390 | 5.56% | 5.30% | 0.93% | 1.33% | 0.5500 | 0.0593 |
| Case-based CDH, full correction | `cb3`–`cb4` | Averages retrieved target differences with softmax weights and applies the entire correction. | 0.0769 | 0.7531 | 5.56% | 5.30% | 0.93% | 1.33% | 0.5745 | 0.0610 |
| Case-based CDH, local linear | `cb3`–`cb4` | Fits a softmax-weighted affine ridge model at each anchor to predict the numeric target difference. | 0.0743 | 0.7613 | — | — | — | — | 0.5906 | 0.0608 |
| Same-core NN-CDH | `cb3`–`cb4` | Refits the neural correction on the same frozen first tier. | 0.0917 | 0.7412 | 6.67% | 40.91% | 0.00% | 1.07% | 0.5527 | 0.0560 |
| Same-core RF | `cb3`–`cb4` | Refits the pairwise random forest on the same frozen first tier. | 0.1860 | 0.7474 | 6.67% | 0.00% | 0.93% | 1.87% | 0.5492 | 0.0579 |
| Original NN-CDH, sequential with 20% dropout | Archived | Trains a neural correction after retrieval training. | 0.0631 | 0.7684 | 7.78% | 27.27% | 3.70% | 5.33% | 0.6279 | 0.0506 |
| NN-CDH, validation-selected | Archived | Selects the neural adapter setting by validation. | 0.0548 | 0.7685 | 4.44% | 25.00% | 7.41% | 4.27% | 0.6476 | 0.0455 |
| Retrieved-only RF, sequential | `ar3` | Trains a random forest on retrieved pairs. | 0.0522 | 0.7639 | 5.56% | 3.03% | 3.70% | 6.13% | 0.5600 | 0.0455 |
| Best archived RF | `ar3`–`ar4` | Shows the lowest recipe-level mean test error for each dataset. | 0.0506 | 0.7605 | 5.56% | 1.52% | 3.70% | 6.13% | 0.5600 | 0.0439 |
| Case-based CDH, fixed | `cb2` | Scores adaptation pairs by plain Euclidean distance. | 0.3734 | 0.7570 | 6.67% | 35.61% | — | — | — | — |
| Case-based CDH, shared | `cb2` | Reuses frozen first-tier feature weights and learns pair-specific biases and local distance weights. | 0.0907 | 0.7607 | 6.67% | 31.82% | — | — | — | — |
| Case-based CDH, independent | `cb2` | Learns its own global feature weights, initialized from the first tier, plus pair biases and local distance weights. | 0.0887 | 0.7541 | 6.67% | 21.97% | — | — | — | — |
| Masked retrieval only | `cb1` | Uses the first-tier prediction with pre-top-k masking. | 0.1150 | 0.7658 | 7.78% | 28.03% | — | — | — | — |
| Case-based CDH, fixed | `cb1` | Uses the fixed Euclidean metric with pre-top-k masking. | 0.1285 | 0.7622 | 5.56% | 5.30% | — | — | — | — |
| Case-based CDH, shared | `cb1` | Uses the shared metric and learns pair parameters with pre-top-k masking. | 0.1151 | 0.7917 | 5.56% | 18.94% | — | — | — | — |
| Case-based CDH, independent | `cb1` | Learns the independent metric and pair parameters with pre-top-k masking. | 0.1120 | 0.7779 | 5.56% | 12.88% | — | — | — | — |

## Four additional datasets

Study `cb4` extended the `cb3` protocol to Wine, Balance Scale, Body Fat, and Energy Efficiency. Case-based CDH beat both archived baselines on the first three datasets, where retrieval alone also beat both archived baselines. At least one same-core refit matched or beat case-based CDH on each of the four datasets.

Both classification tasks selected the full correction on all three splits and tied their first-tier retriever on test error. On Body Fat, calibration lowered RMSE from 0.5745 at full correction to 0.5500. The improvement over retrieval alone was 0.0008 RMSE. On Energy Efficiency, retrieval alone scored lower than both the calibrated and local-linear corrections.

The extension uses the same validation grid and comparator recipes as `cb3`. For each seed, the common first tier trains from initialization with full softmax on the split used in the archived studies. All 54 new local CPU run units passed digest verification, and the summary recomputes test errors from their saved predictions. All 82 targeted tests passed.

From the local worktree with recorded inputs and the shared uv environment configured, run:

```sh
uv run --project ../../.. --no-sync python tools/t1_case_based_cdh_compare.py --study cb4 --tasks classification__wine classification__balance regression__body_fat regression__energy_efficiency
uv run --project ../../.. --no-sync python tools/t1_case_based_cdh_compare.py --study cb4 --mode summarize --tasks classification__wine classification__balance regression__body_fat regression__energy_efficiency
```

[Comparison summary](../results/t1/cb4/cdh_cmp_v1/summary.csv), [per-split errors and source units](../results/t1/cb4/cdh_cmp_v1/runs.csv), and [validation grid](../results/t1/cb4/cdh_cmp_v1/validation.csv).

## Comparison with NN-CDH and pairwise random forests

Study `cb3` completed 42 new run units. The calibrated case-based CDH beat both archived baselines on Diabetes, where retrieval alone had lower RMSE. With the same frozen retrieval model, it beat the refitted NN-CDH and RF on Yacht, Diabetes, and Iris. The refitted RF made zero errors on Zebra Special.

The validation-selected NN-CDH reference uses the existing 27-setting policy. The best archived RF row takes the lowest recorded recipe-level mean on each dataset across the mixed and retrieved-only forests from `ar3` and `ar4`. The four recipe means and their underlying prediction units are in the results files. The historical runs use their original retrieval configurations.

The matched controls refit the original 20%-dropout NN-CDH and the prior RF recipe on each split's frozen all-case `cb2` core. The RF uses mixed training pairs for classification and retrieved-only pairs for regression, with the previously selected forest settings. All final predictions use the full first-tier anchor distribution.

The new second tier compares a signed problem difference plus an optional weighted pair midpoint. The midpoint lets it distinguish similar differences that occur in different parts of feature space. The validation grid covers 36 combinations of midpoint weight, pair bank composition, feature scaling, and temperature. It also tests five correction strengths from 0 to 1. The full-correction and calibrated policies select by validation error and then validation loss. The local-linear variant uses the selected full-correction bank and fits a weighted affine correction at each anchor for regression. The local fit uses all eligible pair votes, and validation selects its ridge penalty and temperature. Each policy evaluates only its validation-selected setting on test.

The calibrated Yacht model selected pair midpoints, retrieval feature scaling, and mixed training pairs on all three splits. The calibrated Zebra Special model selected signed differences, mixed training pairs, and temperature 0.05 on all three splits. Its mean error fell from 21.97% for the earlier full-softmax independent variant to 5.30%.

All comparisons match the recorded splits and targets. The two tiers use full softmax over eligible cases. These are exploratory results on the same previously inspected splits. The analysis recomputes each reported test error from saved predictions. All 42 run digests verified, and the 82 targeted tests passed.

From the local worktree with the shared uv environment and recorded inputs configured, run:

```sh
uv run --project ../../.. --no-sync python tools/t1_case_based_cdh_compare.py --study cb3
uv run --project ../../.. --no-sync python tools/t1_case_based_cdh_compare.py --study cb3 --mode summarize
```

[Comparison summary](../results/t1/cb3/cdh_cmp_v1/summary.csv), [per-split errors and source units](../results/t1/cb3/cdh_cmp_v1/runs.csv), and [validation grid](../results/t1/cb3/cdh_cmp_v1/validation.csv).

## Full-softmax pilot

Study `cb2` uses the same four datasets and three seeds as the original pilot. Each first tier trains from initialization with all-case softmax on the original split. Its other training settings are carried forward from the original retrieval configuration. The three adaptation variants share that frozen first tier per split and use temperature 0.25. The learned variants fit for 25 epochs with validation-only checkpoint selection, including epoch zero.

The independent metric made the largest gain on Zebra Special, correcting 31 previously wrong predictions and flipping eight correct ones across the three splits. It also slightly lowered Yacht RMSE. The learned variants raised Diabetes RMSE, and all variants tied on Iris classification error.

All 12 retrieval units and 36 adaptation units completed on local CPU, and a rerun reused them. The 79 targeted tests passed. The saved first-query traces for every adaptation unit reconstruct the recorded predictions and show positive votes for every eligible case. For example, the first Diabetes query at seed 40 used 264 anchors and 1,976 adaptation pairs per anchor.

The shared run root holds the units at `t1/cb2/cdh_v2/`. [Per-run results](../results/t1/cb2/cdh_v2/runs.csv) and [dataset summary](../results/t1/cb2/cdh_v2/summary.csv).

From the local worktree with the shared uv environment, data, and run root configured, run:

```sh
uv run --project ../../.. --no-sync python tools/t1_case_based_cdh.py --study cb2
uv run --project ../../.. --no-sync python tools/t1_case_based_cdh.py --study cb2 --mode summarize
```

## Original masked pilot

Study `cb1` completed 36 runs across four datasets, three seeds, and three second-tier metrics. The clearest gain over retrieval alone was on Zebra Special, where fixed difference retrieval cut mean test error from 28.03% to 5.30%. Sharing the learned first-tier metric yielded 18.94% error, and independently training it yielded 12.88%. The recorded pairwise random forest reached 3.03% on the same splits.

### Implementation

Stage one retrieves training cases with the saved NN-kNN. For each retrieved case `a`, stage two uses `z(query) - z(a)` to retrieve directed adaptation cases. A directed case from `s` to `d` stores `(z(d) - z(s), y(d) - y(s))`. The second NN-kNN averages the retrieved solution differences. The model adds that correction to the anchor solution and combines the corrected anchors using the original first-tier weights. The second NN-kNN has no adapter of its own.

The pair bank takes up to four positive-weight, non-self neighbors per training case, adds the reverse direction, and deduplicates directed pairs. The resulting banks held 380 to 1,850 pairs. During fitting, every pair that touches any query in the current minibatch is excluded in both directions. Validation and test queries retrieve from the full training bank. Classification uses signed one-hot differences and restricts retrieval to pairs whose source class matches the anchor class. This makes each corrected anchor a mixture of destination classes. An anchor with an empty eligible bank keeps its original solution.

All variants use up to eight adaptation neighbors with softmax temperature 0.25. The first tier retains its recorded three or ten neighbors and stays frozen, so the comparison isolates adaptation. The learned variants train for 25 epochs using the final prediction loss. Checkpoints are selected by validation loss, with epoch zero eligible. The shared variant tests reuse of a frozen metric. Joint updates to a shared metric were outside this pilot.

### Test results

The masked-pilot NN-CDH reference is the original sequential adapter with 20% dropout. Its RF reference is the retrieved-only sequential `ar3` run. All of these methods use the same splits and initial retrieval predictions.

- The independent metric improved Yacht RMSE by about 2.6% over retrieval alone. Both existing adapters achieved substantially lower RMSE.
- The fixed metric made a small gain on Diabetes. The learned variants both increased RMSE.
- All three two-tier variants tied on Iris test error. Sharing gave the lowest mean test log loss of the three, at 0.1066 compared with 0.1148 for the independent metric and 0.1223 for the fixed metric.
- On Zebra Special, the fixed metric improved 32 originally incorrect predictions and flipped two originally correct predictions across the three splits. The independent and shared metrics improved 24 and 17, respectively.

The prediction traces identify both the first-tier anchor and the endpoints of each adaptation pair. For the first Yacht test query at seed 40, the independent model's highest-weight anchor was case 14 with weight 0.3603. The highest-weight adaptation case for that anchor was the directed pair `5 → 125`, which supplied a solution difference of +0.0315 with weight 0.1748. Combining all pairs and anchors moved the prediction from −0.1335 to −0.1236. The recorded target was 0.0175.

### Recorded evidence

The original pilot reused the local `am1` retrieval checkpoints and `ar1` contexts on Windows CPU. A rerun recognized all 36 complete units. Unit digests, restored weight sharing, and final predictions reconstructed from the pair traces were verified for all 36. The 79 targeted model, core contract, and adjacent adapter tests passed. A synthetic interruption after epoch one reproduced the uninterrupted fit's selected weights and loss curves.

- Run units and model states are under `t1/cb1/cdh_v1/` in the shared run root.
- [Per-run results](../results/t1/cb1/cdh_v1/runs.csv) and [dataset summary](../results/t1/cb1/cdh_v1/summary.csv) are generated from recorded units.
- [Implementation](../model/t1/case_based_cdh.py), [experiment driver](../tools/t1_case_based_cdh.py), and [prior pairwise work](ADAPTER_PAIRWISE_REDESIGN_LOCAL_2026-11-26.md).
