# NN-kNN Neural CBR weekly report, 2026-12-01

Covers the work from Monday 2026-11-23 to Tuesday 2026-12-01.

Terms used throughout:

- **NN-kNN**: a neural network that predicts from retrieved training cases. Each case gets an activation, and the prediction is the activation-weighted vote of the cases.
- **CBR cycle**: retrieve (find cases), reuse (adapt the retrieved answer), revise (find and correct wrong cases), retain (decide which cases to keep).
- **Masked vs all-case**: the masked model lets only the top K cases vote. The all-case model lets every case vote, so K is no longer a setting.
- **RO**: retrieval only, no adaptation. **F**: the full configuration, retrieval plus the learned adapter, trained jointly. In sections 1, 2, 5 and 6 F is the all-case version unless a row says masked; in sections 3, 7, 12 and 13, and in the seeds 40–42 run, F and its core are the masked version.
- **Bias**: the learned per-case weight. **Q**: the outcome credit a case collects when it is retrieved.
- **Error**: 1 − accuracy for classification, RMSE of the standardised target for regression. Lower is better.
- **GMR**: geometric mean over tasks of the error ratio A/B. Below 1 means A is better.
- **W/T/L**: tasks where the first-named method wins, ties, loses, on the 3-seed mean.
- **Holm p**: Wilcoxon signed-rank p-value, Holm-adjusted within the family of comparisons.
- All results are exploratory. Each uses 3 seeds, and values not given by the PI were chosen by us. Sections 4 and part of 13 are the exceptions noted there.

# Progress

- **Accuracy against a wider set of baselines.** Random forest, linear models and ModernNCA (a retrieval-based deep tabular model) were added to kNN, MLP, CatBoost, TabM and TabPFN v2. F ranks 5th of 8. It beats kNN, MLP and linear; it is behind CatBoost, TabM, ModernNCA and random forest in rank (none significantly), and behind TabPFN where TabPFN ran.
- **All-case versus masked retrieval.** The all-case F was trained on all 29 tasks and compared with the masked F. Overall they tie; the all-case version is better on regression.
- **Covariate shift.** All methods were tested on a split where the test set lies outside the training range. F does not extrapolate better than the baselines.
- **Reuse: new adapter design (Heuzi).** The neural adapter (NN-CDH) was replaced by a forest that predicts a correction for each retrieved case. Regression error falls on all 7 of Heuzi's datasets.
- **Reuse: the forest adapter under our protocol.** We re-ran that adapter on our 29 tasks with choices made on validation only. With it, NN-kNN moves from 5th to 2nd in mean rank, but two very small tasks carry much of the gain.
- **Retrieve: faithfulness of the explanation.** We measured whether the cases the model names as most important really drive the prediction. They do, more than the nearest cases by Euclidean distance.
- **Retrieve: which case statistic tracks real usefulness.** A counterfactual audit shows the learned bias tracks whether a case helps; the credit Q does not.
- **Revise on synthetic data.** With known corrupted cases, the bias of the all-case model finds them with precision 0.82, but correcting them barely changes accuracy.
- **Revise on real data with injected label noise.** Bias finds flipped labels better than chance but worse than two standard detectors.
- **Retain on real data.** Bias-based retention was compared at equal memory size with established case-selection and data-valuation methods on 26 tasks. It beats random selection on regression and is behind EnergyCompress.
- **Retain on synthetic data.** The ranking of retention methods reverses: KNN-Shapley, among the worst on real data, is best when the memory holds many mislabelled cases.
- **Sweeps and ablations.** Loss weights, bias initialisers, smoothing and rule variants were swept. None gives a gain large enough to change a default.
- **Validity audit.** The earlier tables were recomputed from the raw run records; the headline numbers reproduce, with a few corrections. Two problems affect how the October confirmation study can be read.

# Experiments

## 1. Accuracy against a wider set of baselines

| method | mean rank (29 tasks) | F vs method, W/T/L | GMR | Holm p |
|---|---|---|---|---|
| CatBoost | 2.88 | 9/1/19 | 1.121 | 0.368 |
| TabM | 3.57 | 12/0/17 | 0.956 | 1 |
| ModernNCA | 3.66 | 10/3/16 | 1.085 | 0.631 |
| Random forest | 3.93 | 14/1/14 | 0.933 | 1 |
| NN-kNN (F) | 4.14 | – | – | – |
| MLP | 5.41 | 19/1/9 | 0.885 | 0.047 |
| Linear | 5.93 | 22/1/6 | 0.657 | 0.0084 |
| kNN | 6.48 | 22/1/6 | 0.680 | 0.00087 |
| TabPFN v2 (24 tasks only) | 1.90 on its 24 tasks | 2/0/22 | 1.361 | 0.00024 |

Rows: methods, each tuned on validation data; TabPFN v2 is run with fixed settings on the 24 tasks with at most 3,000 training rows and feasible CPU time. Columns: mean rank over 29 tasks (14 classification, 15 regression; 20 tasks used during development and 9 transfer tasks from TabArena), seeds 50–52; then F against that method.

Favourable: F is significantly better than kNN, the method it is meant to replace, and than MLP and linear models. It is not significantly different from random forest, TabM, ModernNCA or CatBoost. An earlier run of the masked F on seeds 40–42 gave the same picture (F against CatBoost GMR 1.08, against kNN better on 22 of 29 tasks). Unfavourable: F is behind four methods in rank, TabPFN beats it on 22 of 24 tasks, and on the 9 transfer tasks F loses 8 of 9 to each of CatBoost, TabM and ModernNCA. The learned adapter inside F gives no significant gain over RO overall (18/0/11, GMR 0.946, Holm p 0.143); it helps on regression (12/0/3, Holm p 0.036) and not on classification (6/0/8). The transfer tasks' test rows for seeds 50–52 may overlap with rows seen during development; this was not checked (see section 13). On seeds 40–42 the adapter gave no detectable gain over RO (GMR 0.990, Holm p 0.33).

## 2. All-case versus masked retrieval

| scope | all-case F vs masked F, W/T/L | GMR | Holm p |
|---|---|---|---|
| all 29 tasks | 18/2/9 | 1.009 | 0.058 |
| classification (14) | 7/2/5 | 1.054 | 0.691 |
| regression (15) | 11/0/4 | 0.968 | 0.036 |
| 27 tasks, without the two Zebra tasks | 18/2/7 | 0.933 | 0.013 |

Rows: sets of tasks. Columns: all-case F against masked F, seeds 50–52.

Favourable: the all-case model wins on most tasks and is significantly better on regression, and it removes K as a setting. Unfavourable: over all tasks the error ratio is 1.009, a tie. The Zebra task (22 test cases) hides the gain: there the all-case model collapsed on 2 of 3 seeds (error 0.348 against 0.000); on the second Zebra task the two are level. An earlier test at fixed K = 5 showed the same mixed pattern (all-case better on 4 regression datasets, worse on 2). A wider comparison of 1,660 task-condition cells (1,223 better, 20 tied, 417 worse) cannot be read as the effect of the mask alone, because in the tuned groups the all-case arm also had its own tuned settings.

## 3. Covariate shift

| method | classification: error minus F's (F W/T/L, 9 tasks) | regression: error minus F's (F W/T/L, 11 tasks) |
|---|---|---|
| retrieval only | +0.037 (6/0/3) | +0.073 (9/0/2) |
| kNN | +0.032 (5/0/4) | +0.257 (9/0/2) |
| MLP | +0.017 (5/0/4) | +0.276 (7/0/4) |
| CatBoost | −0.079 (3/0/6) | +0.185 (7/0/4) |

Rows: methods. Columns: mean error minus F's error (positive means F is better) on a split that trains on the lower 70% of the first principal component and tests on the upper 30%. F here is the masked version; its error is 0.240 (classification) and 1.031 (regression).

Favourable: under shift the adapter helps (F beats RO on 6 of 9 and 9 of 11 tasks), and F leads on regression. Unfavourable: every method gets much worse on the far part of the data (F by +0.103 and +0.676), and F's loss is no smaller than the baselines'. CatBoost beats F on 6 of 9 classification tasks. The regression means are dominated by one task (car).

## 4. Reuse: new adapter design (Heuzi's result)

| adapter | classification error % | regression RMSE |
|---|---|---|
| retrieval only | 11.680 | 0.348690 |
| NN-CDH (neural adapter), frozen retrieval, 20% dropout | 10.804 | 0.338523 |
| pairwise neural adapter | 9.793 | 0.357450 |
| ExtraTrees on retrieved pairs | 4.350 | 0.314960 |
| Random forest on retrieved pairs | 3.325 | 0.314232 |
| direct ExtraTrees, no retrieved cases (control) | 7.365 | 0.339633 |
| choice made on validation among ten options | 3.586 | 0.317036 |

Rows: adapters on top of the same frozen retrieval. Columns: mean over 7 classification and 7 regression datasets, seeds 40–42. These runs were made by Heuzi on his machine; we did not reproduce them. The pair adapter takes the query, one retrieved case and their difference, and predicts how the case's answer should be corrected.

Favourable: both forests lower regression error on all 7 datasets (ExtraTrees on 20 of 21 dataset-seed pairs), and they beat the control that uses a forest without cases. Unfavourable: the classification gain comes from the two Zebra tasks; without them the forest is at 4.049% against 4.382% for retrieval only, and on the balance task every forest is worse than retrieval only. One third of the regression corrections (33.38%) point the wrong way and 43.37% of predictions get worse; the method wins because the helpful corrections remove 2.59 times as much squared error as the harmful ones add. The rows above were compared on the test set, and the validation-chosen row is slightly worse.

## 5. Reuse: the forest adapter under our protocol

| compared with | pair forest W/T/L (29 tasks) | GMR | Holm p | without Zebra: W/T/L, GMR, Holm p |
|---|---|---|---|---|
| F with its neural adapter | 18/2/9 | 0.831 | 0.206 | 16/2/9, 0.963, 0.577 |
| retrieval only | 17/4/8 | 0.786 | 0.0085 | 15/4/8, 0.910, 0.026 |
| direct ExtraTrees control | 22/1/6 | 0.825 | 0.0043 | 20/1/6, 0.927, 0.013 |
| kNN | 25/2/2 | 0.565 | 0.00011 | 23/2/2, 0.648, 0.00044 |
| Random forest | 19/0/10 | 0.775 | 0.289 | 17/0/10, 0.888, 0.621 |
| TabM | 15/2/12 | 0.794 | 0.664 | 13/2/12, 0.962, 1 |
| ModernNCA | 13/2/14 | 0.902 | 0.683 | 12/1/14, 0.961, 1 |
| CatBoost | 12/0/17 | 0.932 | 0.664 | 11/0/16, 0.947, 0.621 |
| TabPFN v2 (24 tasks) | 4/3/17 | 1.103 | 0.014 | 3/2/17, 1.174, 0.0017 |

Rows: what the pair forest (on F's retrieval) is compared with. Columns: 29 tasks, seeds 50–52; then the same without the two Zebra tasks. Leaf size and mode were chosen on validation; the test set was scored once; the retrieval model was not retrained.

Favourable: with the forest adapter the mean rank is 3.57, second after CatBoost (2.97), up from 5th. The adapter is significantly better than retrieval only and than a forest without cases, with or without Zebra, so the retrieved cases contribute. Unfavourable: the gain over F itself is not significant. It is concentrated in classification (10/2/2) and in Zebra (error 0.348 → 0.000 and 0.333 → 0.045); on regression it ties our jointly trained F (8/0/7, GMR 0.982). Against retrieval only it improves 6 of Heuzi's 7 regression datasets, but over all 15 regression tasks that gain is not significant (10/0/5, Holm p 0.189). Without Zebra the rank is 3.70, third behind CatBoost and TabM. About 38% of regression corrections point the wrong way. The adapter is a random forest, which fits poorly with the name "neural".

## 6. Retrieve: faithfulness of the explanation

| model | test | compared with | classification d (W/T/L, 14) | regression d (W/T/L, 15) |
|---|---|---|---|---|
| all-case | delete top cases | Euclidean nearest | 0.063 (13/1/0) | 0.147 (15/0/0) |
| all-case | delete top cases | model's own distance | 0.014 (6/7/1) | 0.071 (13/2/0) |
| all-case | delete top cases | random cases | 0.097 (14/0/0) | 0.226 (15/0/0) |
| all-case | keep only top cases | Euclidean nearest | −0.037 (12/1/1) | +0.166 (6/1/8) |
| masked | delete top cases | Euclidean nearest | 0.089 (14/0/0) | 0.147 (15/0/0) |
| masked | keep only top cases | Euclidean nearest | −0.063 (11/2/1) | −0.109 (15/0/0) |

Rows: model, test and comparison. "Delete top cases" removes the highest-activation cases and measures the change in the prediction; a larger change (positive d) means the named cases matter more. "Keep only top cases" measures how far the prediction moves when only those cases remain; a smaller change (negative d) is better. Columns: d is activation ranking minus the comparison, averaged over deletion sizes; 29 tasks, seeds 50–52, no training.

Favourable: deleting the cases the model names changes the prediction more than deleting the Euclidean-nearest or random cases on nearly every task. This is the first measured evidence that the explanation is faithful to what the model computes, and it needed no human study. The masked model passes every test. Unfavourable for the all-case model: against its own learned distance, classification is mostly ties, and in regression its top cases alone reproduce the prediction worse than the Euclidean neighbours do. The reason is that all-case explanations are spread over tens to hundreds of cases, while masked ones concentrate in 3 to 9. In 71 of the 174 F results the jointly trained model equals its pretrained core, so those are not separate evidence.

## 7. Retrieve: which case statistic tracks real usefulness

| measure | value |
|---|---|
| rank correlation of Q with the counterfactual effect of the case | 0.15 ± 0.32 (positive in 21 of 33) |
| rank correlation of bias with the counterfactual effect | 0.49 ± 0.15 (positive in 33 of 33) |
| agreement of "Q > 0.5" with "case helps" | 0.71; chance level 0.71 |

Rows: measures over 33 regression units (11 tasks, seeds 30–32), 60 audited cases each. The counterfactual effect is the change in error when the case is removed.

Favourable: the learned bias tracks whether a case really helps. Unfavourable: Q, which our evidence-based retention rule uses, agrees with real help at chance level. An October diagnostic had already shown that Q orders cases almost exactly by their total activation on 14 of 18 tasks. These models are masked; section 8 shows that for finding corrupted cases the masked bias is worse than random, so bias tracks usefulness better than it tracks label errors.

## 8. Revise on synthetic data

| flagging signal | masked, precision | all-case, precision | all-case, accuracy gain over random |
|---|---|---|---|
| random | 0.224 | 0.224 | – |
| evidence rule (Q-based) | 0.314 (5/1/1) | 0.567 (6/0/1) | +0.003 (3/4/0) |
| bias | 0.129 (0/3/4) | 0.824 (7/0/0) | −0.000 (0/7/0) |
| oracle | 1.000 | 1.000 | +0.004 (4/3/0) |

Rows: how the 10 cases shown to a simulated reviewer are chosen. Columns: share of flagged cases that are truly corrupted (W/T/L against random over 7 synthetic sets, seeds 30–32); then accuracy after the reviewer fixes them and the model trains 5 more epochs.

Favourable: with the all-case model the bias is a strong detector (precision 0.824 against 0.224 for random). Unfavourable: with the masked model it is worse than random, and better detection buys almost no accuracy. Even a perfect detector with 30 corrections adds only +0.010 (all-case) to +0.026 (masked).

## 9. Revise on real data with injected label noise

| detector | AUROC, 10% noise | AUROC, 20% noise | wins over bias (of 8 tasks) |
|---|---|---|---|
| self-confidence | 0.841 | 0.850 | 6 and 6 |
| KNN-Shapley | 0.811 | 0.805 | 6 and 5 |
| bias (ours) | 0.744 | 0.770 | – |
| evidence rule (ours) | 0.653 | 0.678 | 3 and 1 |
| leave-one-out value | 0.546 | 0.582 | 1 and 1 |
| random | 0.487 | 0.498 | 1 and 0 |

Rows: detectors that see only the noisy training set. Columns: how well each ranks flipped labels above clean ones, mean over 8 classification tasks, seeds 50–52.

Favourable: bias is clearly better than chance and than leave-one-out. Unfavourable: self-confidence and KNN-Shapley, both standard, are better on 5 or 6 of 8 tasks. On a synthetic check bias reaches 0.626 with the all-case model and 0.469 (below chance) with the masked one. Repair again changes little: after relabelling the top 10%, accuracy moves by at most 0.009 for any detector including the oracle, so this benchmark cannot separate detectors by repaired accuracy. Two of the 8 tasks are the Zebra tasks, one of which has an unstable all-case model. With clean validation labels, leave-one-out reaches 0.824, above bias. Of 6 further tasks, 3 are finished but not yet collected and 3 are running.

## 10. Retain on real data

| method | classification accuracy, 20% kept | 50% kept | regression RMSE, 20% kept | 50% kept |
|---|---|---|---|---|
| full memory | 0.906 | 0.906 | 0.385 | 0.385 |
| EnergyCompress | 0.889 | 0.908 | 0.391 | 0.388 |
| RC-CNN | 0.885 | 0.901 | 0.397 | 0.389 |
| bias, normalised (ours) | 0.880 | 0.897 | 0.405 | 0.389 |
| bias (ours) | 0.871 | 0.904 | 0.401 | 0.388 |
| random | 0.867 | 0.891 | 0.441 | 0.399 |
| k-center | 0.862 | 0.895 | 0.400 | 0.388 |
| evidence rule (ours) | 0.859 | 0.896 | 0.445 | 0.414 |
| KNN-Shapley | 0.854 | 0.874 | 0.532 | 0.490 |

Rows: rules for choosing which cases to keep. Columns: accuracy (higher is better) and RMSE (lower is better) after a short fine-tune, mean over 13 classification tasks (one of them synthetic) and 13 regression tasks, seeds 30–32.

Favourable: on regression, bias retention is clearly better than random (12/0/1 at 20% kept) and than KNN-Shapley (10/2/1), and loses little against full memory at 50%. Unfavourable: EnergyCompress, an existing method, has an equal or better mean at every size (bias against it at 20%: 4/4/5 classification, 2/5/6 regression), and k-center, a purely geometric rule, ties bias on regression. On classification bias is close to random at 20% kept (6/3/4) and better at 50% (11/2/0). No rule beats full memory by more than the tie margin of 0.005. Our EnergyCompress differs from the published one (different margin and predictor); with the published margin it was run on 8 classification tasks only (0.872), where it is still ahead of bias (bias against it: 3/3/2, mean −0.019).

## 11. Retain on synthetic data

| method | accuracy minus evidence rule, 20% kept | 50% kept | 75% kept |
|---|---|---|---|
| KNN-Shapley | +0.030 (6/1/0) | +0.030 (7/0/0) | +0.035 (7/0/0) |
| ENN | +0.012 (4/1/2) | +0.007 (5/0/2) | +0.013 (5/2/0) |
| random | +0.006 (4/0/3) | −0.004 (2/2/3) | +0.006 (3/2/2) |
| RC-CNN | −0.006 (3/0/4) | −0.010 (0/4/3) | −0.005 (2/3/2) |
| EnergyCompress | −0.011 (1/3/3) | −0.025 (0/1/6) | −0.010 (2/1/4) |

Rows: retention methods. Columns: accuracy difference from our evidence rule (0.836, 0.835, 0.824) with W/T/L over 7 synthetic sets, seeds 30–32. Full memory scores 0.820.

The ranking of section 10 reverses. KNN-Shapley reaches 0.866, above full memory, because these sets contain many mislabelled cases and it removes them. EnergyCompress and RC-CNN, best on real data, are at or below random. So no single retention rule is best: the right one depends on whether the memory's problem is noise or redundancy. Our rules show the same split: the evidence rule removes corrupted cases (6% kept against 19% for random at 20% kept) and keeps rare ones, while the bias rules drop every rare case.

## 12. Sweeps and ablations

| what was varied | result |
|---|---|
| loss weights of the adapter, clipping, task weight | change calibration, not accuracy |
| momentum case encoder, bias initial value, radius variants | no consistent effect |
| bias normalisation by median instead of percentile | worse at 20% kept; percentile kept |
| retention rule variants (boundary protection, removal influence, evidence keys) | none better; boundary protection brings corrupted cases back (6% → about 24%) |
| percentile bias initialiser | changes likelihood, not accuracy |
| per-case adapter of the 2022 design | regression RMSE worse by 0.068 to 0.072, almost all from one task (body_fat); slightly better without it |
| Q smoothing strength | small gain at 20% kept for stronger smoothing (better in 11 of 21 cells, worse in 1) |
| adapter without the nominal-difference input (one synthetic nominal task) | five of six adapters fall below retrieval only |

Rows: what was varied, on seeds 30–32 or 70–72, masked model. Column: the outcome against the default.

No sweep gives a gain large enough to replace a default. This is useful as a robustness statement and removes these items from the list of things to tune. The last row rests on one synthetic task.

## 13. Validity audit

| task | confirmation test rows that were also development validation rows (seeds 40 / 41 / 42) |
|---|---|
| iris | 20 / 23 / 20 of 30 |
| wine (regression) | 979 / 956 / 980 of 1,300 |
| yacht | 44 / 48 / 50 of 62 |

Rows: the three tasks checked. Column: overlap between the test rows of the October confirmation study and the validation rows used during development.

The tables from the earlier batches were recomputed from the raw run records (about 17,000 units) and the headline numbers reproduce. Corrections: one task (diabetes) had been left out of a TabPFN comparison (F's regression error there is 0.413, not 0.385; TabPFN still wins all 11 tasks), two conclusions of the adapter ablations were too strong, the all-case comparison of section 2 had been described as a pure mask effect, one numerical bug changed 3 of 378 pairs, and 11 cells were off by 0.001. Heuzi's runs of section 4 are not on our machines and could not be recomputed. Two problems remain for the October confirmation study. First, on the three tasks checked, 67% to 81% of its test rows had been validation rows during development (by the way the splits are drawn, about 16 of 30 tasks are likely affected); on yacht seed 41 the order of F and RO reverses on the 14 rows that do not overlap. Second, about 21% of the regression wine test rows duplicate a training row; without them F's gap behind RO grows from +0.0032 to +0.0067. Both problems favour the tuned F, so the study's finding of "no difference between F and RO" stands, but any small win of F on these tasks does not. Tasks with a fixed benchmark split should not be affected by the first problem; this was not measured.

# TODO

Running now:

- Revise with label noise: 3 more classification tasks running, 3 finished and waiting to be collected; two jobs that ran out of memory have to be run again.
- Retain at equal memory size: 4 more transfer tasks (no results yet).

Planned:

- A clean confirmation of the main comparisons: fixed outer test split per task, wine without duplicates, seeds not used so far.
- A gate for the forest adapter that skips corrections likely to point the wrong way (Heuzi's design, not yet implemented).
- EnergyCompress with the original authors' settings.
- One worked explanation example and a measurement of query time against memory size.

Waiting for a decision:

- Whether the main model in the paper is F or F with the forest adapter.
- How to present the revise stage, given that bias is a weaker detector than standard methods.
- Whether the all-case or the masked model is the main one: all-case is better on regression, masked gives more compact and more faithful explanations.
