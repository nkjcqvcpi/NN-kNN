# Neural CBR (NN-kNN) weekly report, 2026-12-15: supplement on the mathematics audit

This supplement continues the weekly report of 2026-12-15 and keeps its numbering (points 13 onward). It collects every
result of the experiments that followed the mathematics audit of 2026-12-03. Points 1 and 3 of the report already gave
a part of these results; those rows are repeated here so that the audit picture is complete in one place.

**Every result here is exploratory.** Each experiment uses 3 seeds, the settings were chosen by us, and nothing here is
a confirmed result. The evaluation seeds 50–52 had been used before; they are not fresh held-out seeds.

Terms used throughout:

- **NN-kNN**: a neural network that predicts from stored training cases. Each case gets an attention weight from a
  score (a per-case bias minus a learned distance), and the prediction is the attention-weighted vote of the case labels.
  The learned distance weighs each feature per case: effective weight \( W \) = mixing coefficients \( G \) × shared
  patterns \( F \); \( S \) is the number of patterns.
- **ac**: the all-case NN-kNN core, where every stored case votes, trained as before the audit (the control).
  **acft**: ac retrained with the audit's fixes and its temperature re-selected. Other arm names are defined in the
  point where they appear.
- **Temperature** \( \tau \): the divisor of the scores inside the softmax; a larger \( \tau \) spreads attention.
- **pair-RF**: the reuse (adaptation) stage. A random forest takes the query, one retrieved case and their difference,
  and predicts how that case's answer should be corrected; the 10 highest-attention cases are corrected and combined.
- **Retrieval only**: the core's prediction without pair-RF.
- **Error**: 1 − accuracy for classification; RMSE of the train-standardised target for regression. Lower is better.
- **GMR**: geometric mean over tasks of the error ratio A/B (with a 0.5/n offset on classification errors in the audit
  ablation). Below 1 means A (the first-named arm) is better; above 1 means B is better.
- **W/T/L**: tasks that A wins / ties / loses against B, on the mean over seeds.
- **Holm p**: Wilcoxon signed-rank p-value over tasks, Holm-adjusted within the family of comparisons of that study.
  "Reference" rows give the uncorrected p.
- **Tasks**: 29 tasks, 14 classification and 15 regression. **Zebra**: the two small Zebra tasks (22 and 44 test
  rows); "without Zebra" is the other 27 tasks.
- **Seeds**: evaluation seeds 50–52 (test rows). Every selection (temperature, top-K, coefficients) uses the
  development seeds 20/21 and validation rows only.

# Progress

13. Listed the decisions of the 2026-12-03 audit and which experiment tests each of them.
14. Measured, without training, how often the audit's failure modes occur in the recorded models (audit probe).
15. Retrained the all-case core with the audit's fixes, one fix at a time and all together (acg, acl, acr, acf, acft),
    retrieval only.
16. Ran pair-RF on the audit-fixed core acft and compared it with pair-RF on ac.
17. Compared the geometry of the learned distance and the concentration of explanations between ac and acft.
18. Ran a per-case ablation of the ac core: per-case bias and per-case feature weights removed one at a time and together.
19. Ran the pilot of the audit ablation, which fixed the coefficient grids of the case-bias penalty and of the
    regression locality loss.
20. Ran phase 1 of the audit ablation: each audit decision switched on alone (or, for softmax and no mask, switched off
    alone) against ac.
21. Ran phase 2 of the audit ablation: all audit decisions together (ALL) against ac and acft, ALL with one decision
    removed at a time, and two penalty forms.
22. Ran phase 3 of the audit ablation: a fair re-test where each arm re-selects its own temperature, top-K or
    coefficients, and the larger training budget.
23. Read Heuzi's case-based CDH pilot, which contains the only comparison of a masked against a full-softmax model
    outside our ablation (the masked first tier was reused, the full-softmax one retrained).
24. Replicated the case-based CDH (calibrated) on our 29 tasks.
25. Checked in the code which audit choices the later cores wide2 and be keep. No experiment.
26. Closing reading: which audit decisions the evidence supports, which are neutral and which cost accuracy, and the
    options for making the audited choices the default.

# Experiments

## 13. The audit's decisions and how each was tested

| # | decision | what changes in the model or training | why (as recorded) | tested by |
|---|---|---|---|---|
| P1 | softmax, not Entmax15 | attention normaliser is softmax | Entmax15 gives exact zero weights; the audit retired it from training | entx (phase 1), entx_t and entx_tw (phase 3) |
| P2 | no pre-attention top-K mask | every eligible case gets attention during training and prediction | with the mask some queries give zero probability to their true class and get no useful gradient, and many cases are never reached (point 14) | probe (point 14), msk (phase 1), all_m (phase 2), msk_t (phase 3), CB-CDH pilot (point 23) |
| P3 | top-K taken after attention | top-K used only to pick cases for explanations and for the locality loss | a selection rule, not a mask | not trained (no accuracy effect on its own; it enters training only through the locality loss) |
| P4a | positive feature weights ("glocal fix") | \( W = \mathrm{softmax}(G)\,(\mathrm{softplus}(F)/\mathrm{mean}\,\mathrm{softplus}(F)) \) instead of LeakyReLU weights that can be negative | negative weights make the distance non-metric and let a distance be clipped to zero for two different rows (collapsed neighbour) | acg, acf, acft (point 15), all_g (phase 2), acg_t and acg_lb (phase 3) |
| P4b | independent pattern initialisation for \( S > 1 \) | the \( S \) patterns start from different values | not stated in the sources read | gid (phase 1, reverse) |
| P5 | leave-one-out by ID or by distance | in training a query excludes its own case by ID and also any case at learned distance below \( 10^{-8} \) | a collapsed case acts as the query itself | acf, acft (with other fixes), idd and dloo (phase 1), all_i (phase 2) |
| P6 | regression locality loss in target units | adds \( \lambda_{loc} L \), where \( L \) is the mean over queries of \( \sum_k \tilde w_k \, \mathrm{relu}(\lvert y_k - y \rvert - 0.1\,\sigma_y)^2 \) over the top-K cases (attention renormalised within K), in target units; the legacy term is \( L / \sigma_y^2 \) | not stated in the sources read | la (phase 1), ll and all_c (phase 2), all_fin (phase 3) |
| P7 | log-space classification loss | negative log of the true-class mass computed in log space instead of a mass floored at \( 10^{-8} \) | queries at the floor get no gradient | acl (point 15) |
| P8 | centred case-bias penalty | adds \( \lambda_b \, \mathrm{mean}((b - \bar b)^2) \) | penalises the spread of the biases, not their common level | bc (phase 1), bp and all_b (phase 2), all_fin (phase 3); in acf/acft the coefficient was 0 |
| P9 | one scalar target per query | regression targets flattened before training | not stated in the sources read | not trained: the code already flattens the targets |
| P10 | adapter-only phases in eval mode | frozen retrieval in eval mode, explicit IDs, distance exclusion | not stated in the sources read | not trained: the adapter phase already runs in eval mode with explicit IDs |
| P11 | re-select \( \tau \) after the changes | temperature chosen again on development seeds | positive mean-one weights change the distance scale | acf vs acft (point 15), all_tac (phase 2), all phase-3 arms |
| P12 | support and validity checks | diagnostics recorded on every unit | - | diagnostics only |
| P13 | five gradient-audit items | none | not on the all-case path used here; they concern code shared with the published Table 1, which was not changed | not trained |

Rows: the audit's decisions, numbered as in the ablation. Columns: the decision, the change, the reason as recorded in
the sources, and which arms test it. "Reverse" arms remove an audited choice that ac already has (softmax, no mask,
independent initialisation), so for them a GMR above 1 means the audited choice is better.

Reading. ac already had four of the audited choices before the audit: softmax, no mask, independent initialisation and
leave-one-out by ID. The audit's real changes to ac are positive feature weights (P4a), the distance part of
leave-one-out (P5), the log-space loss (P7), the two penalty terms (P6, P8) and the re-selection of \( \tau \) (P11).
P3, P9, P10, P12 and P13 were not trained.

## 14. Audit probe on the recorded models (no training)

| measure (test rows unless noted) | masked, with neural adapter | masked core | all-case, with neural adapter | all-case core |
|---|---|---|---|---|
| classification queries whose true class gets zero probability | 3.13% | 3.02% | 0.00% | 0.00% |
| share of training loss held by those queries | 73.68% | 75.08% | 0.00% | 0.00% |
| negative effective-weight entries, classification / regression | 21.32% / 17.42% | 12.84% / 14.25% | 22.97% / 20.49% | 22.16% / 17.81% |
| cases with at least one negative weight, classification / regression | 55.88% / 53.01% | 44.00% / 46.20% | 67.19% / 66.54% | 64.81% / 58.40% |
| queries whose top case is a collapsed neighbour, classification / regression | 9.82% / 3.39% | 9.55% / 1.67% | 1.43% / 16.98% | 1.38% / 12.42% |
| collapsed non-duplicate test pairs, classification / regression | 9.39% / 33.80% | 5.09% / 33.34% | 0.02% / 2.25% | 0.02% / 0.92% |
| stored cases never reached in training, classification / regression | 60.70% / 40.92% | 55.19% / 33.08% | 0.00% / 0.01% | 0.00% / 0.01% |

Rows: the failure modes. A collapsed neighbour is a case at learned distance below \( 10^{-8} \) from a query whose
inputs differ. Columns: four kinds of recorded model (masked = only the top K cases vote; all-case = every case votes),
87 units each, seeds 50–52.

Reading. The mask problems are real and common: about 3% of masked queries give their true class zero probability, get
no useful gradient, and hold about three quarters of the training loss; more than half of the stored cases in
classification are never reached, so their bias is never trained. The all-case model has neither problem. The weight
problems are independent of the mask: 12.8–23.0% of the effective weights are negative in every model, and in the
all-case model 12–17% of regression test queries take a collapsed case as their top case. The probe counts frequencies
only; it does not say how much accuracy these modes cost.

## 15. All-case core retrained with the audit's fixes (retrieval only)

| arm vs ac | all 29: W/T/L, GMR, Holm p | classification (14) | regression (15) | without Zebra (27) | classification NLL (14) | negative weight entries | top case collapsed (test) | effective neighbours (median) | units at the epoch budget |
|---|---|---|---|---|---|---|---|---|---|
| ac (control) | - | - | - | - | - | 20.01% | 10.53% | 124.9 | 13 of 87 |
| acg: positive weights only | 11/2/16, 1.096, 0.090 | 6/2/6, 1.153, 0.838 | 5/0/10, 1.045, 0.121 | 11/2/14, 1.053, 0.261 | 3/0/11, 1.177, 0.054 | 0.00% | 0.43% | 102.4 | 28 of 87 |
| acl: log-space loss only | 0/14/0, 1.000, not computable | 0/14/0, 1.000, not computable | not applicable | 0/12/0, 1.000, not computable | 8/0/6, 1.010, 1.000 | 22.15% | 1.35% | 94.6 | 8 of 42 |
| acr: negative weights clipped to zero | 9/12/8, 1.000, 0.687 | 1/10/3, 1.002, 0.930 | 8/2/5, 0.998, 0.279 | 9/10/8, 1.000, 1.000 | 6/1/7, 1.009, 1.000 | 0.00% (20.94% exactly zero) | 12.01% | 124.2 | 14 of 87 |
| acf: all fixes at ac's \( \tau \) | 11/2/16, 1.090, 0.090 | 6/2/6, 1.141, 0.838 | 5/0/10, 1.045, 0.121 | 11/2/14, 1.048, 0.261 | 3/0/11, 1.178, 0.054 | 0.00% | 0.00% | 99.9 | 29 of 87 |
| acft: all fixes, \( \tau \) re-selected | 10/3/16, 1.024, 0.517 | 5/3/6, 1.013, 0.930 | 5/0/10, 1.034, 0.214 | 10/3/14, 1.001, 1.000 | 6/0/8, 1.070, 0.724 | 0.00% | 0.00% | 91.9 | 23 of 87 |

Rows: arms retrained on the same splits and with the same grid winners as ac; only the switches change. "All fixes"
means positive weights, log-space loss (classification), leave-one-out by ID or distance, and the centred bias penalty
at coefficient 0 (so the penalty is inactive). Columns: test error of the arm against ac, then classification log-loss
against ac, then diagnostics pooled over the arm's units (acl has only the 42 classification units; compare it with
ac's classification part: 22.16% negative entries, 1.39% collapsed, 94.6 neighbours). Budget: 300 epochs, patience 40.

Reading. The fixes do what the audit intended: no negative weights, and no collapsed top cases with acf and acft.
At ac's temperature they cost accuracy (acg and acf worse on 16 of 29 tasks, GMR about 1.09, Holm 0.090) and raise the
classification log-loss (GMR about 1.18, Holm 0.054). acg and acf give almost the same numbers, so the change comes
from the positive weights; the other switches have no visible effect. With \( \tau \) re-selected (acft) accuracy
comes back to a tie (GMR 1.024, Holm 0.517; without Zebra 1.001). acft is still slightly behind on regression
(5/0/10, GMR 1.034) and on the 20 legacy tasks (5/3/12, GMR 1.060, Holm 0.070), and slightly ahead on the 9 transfer
tasks (5/0/4, GMR 0.948). The log-space loss alone changes nothing on any task, because the all-case model never reaches
the probability floor (point 14). Clipping negative weights to zero (acr) is not enough: 20.94% of entries become
exactly zero and collapsed top cases rise from 10.53% to 12.01%. The fixed arms train longer (median best epoch 129–133
against 76 for ac, budget reached on 28–29 units against 13), so part of their deficit may be under-training; phase 3
tests this.

## 16. pair-RF on the audit-fixed core acft

| comparison | all 29: W/T/L, GMR, Holm p | classification (14) | regression (15) | without Zebra (27) |
|---|---|---|---|---|
| acft + pair-RF vs ac + pair-RF (row of point 1) | 10/5/14, 0.973, 0.484 | 5/5/4, 0.922, 1.000 | 5/0/10, 1.023, 0.333 | 9/4/14, 1.016, 0.329 |
| ac + pair-RF vs ac retrieval only | 16/4/9, 0.809, 0.092 | 7/4/3, 0.692, 0.237 | 9/0/6, 0.937, 0.416 | 14/4/9, 0.937, 0.272 |
| acft + pair-RF vs acft retrieval only | 16/3/10, 0.769, 0.139 | 7/3/4, 0.630, 0.640 | 9/0/6, 0.926, 0.362 | 14/3/10, 0.951, 0.329 |
| gain on acft vs gain on ac | 14/3/12, 0.950, 0.990 | 5/3/6, 0.911, 1.000 | 9/0/6, 0.989, 0.679 | 12/3/12, 1.015, 0.458 |

Rows: comparisons with the identical adapter recipe on both cores (K = 10, settings chosen on validation, test once).
The last row compares the error ratios (pair-RF / retrieval only) of the two cores; below 1 means the gain is larger on
acft. Columns: task scopes, seeds 50–52.

Reading. With pair-RF the two cores tie (GMR 0.973, Holm 0.484; without Zebra 1.016). The adapter's gain does not
depend on the negative weights of ac (gain ratio 0.950, Holm 0.990), and it makes the same kinds of mistakes on both
cores: regression corrections point the wrong way on 43.3% of 149,800 applied corrections with ac and 42.8% of 149,272
with acft; in classification 36.0% (720 of 1,998) and 39.9% (586 of 1,469) of the changed predictions are made worse.
So the guess that the adapter's errors come from the collapsed neighbours of ac does not hold. Queries whose top case is
collapsed under ac are easy ones (regression error 0.1243 against 0.5064 for the rest under ac), and the fix does not
make them better (0.1314 with acft retrieval). Zebra drives the pooled gain: there pair-RF takes the error from 0.33–0.48
to 0–0.05. In this study's own Holm family the gain over retrieval only is not significant on either core (0.092,
0.139). The insertion study (cases added without retraining) and its pair-RF arm were run on ac only, not on acft, so
pair-RF on an audit-fixed core with inserted cases is not recorded.

## 17. Distance geometry and explanations: acft against ac (no training)

| measure | tasks where acft is lower / same / higher | mean difference (acft − ac) | Wilcoxon p (uncorrected) |
|---|---|---|---|
| share of negative weight entries | 25 / 4 / 0 | −0.200 | < 0.001 |
| distance asymmetry, maximum, relative to the median distance | 28 / 0 / 1 | −3.483 | < 0.001 |
| distance asymmetry, median, relative to the median distance | 29 / 0 / 0 | −0.132 | < 0.001 |
| share of triples that violate the triangle inequality | 26 / 2 / 1 | −0.028 | < 0.001 |
| share of queries whose top case is not the nearest case | 11 / 0 / 18 | +0.108 | 0.080 |

Rows: properties of the learned distance and of the top case, paired over the 29 tasks. Columns: how many tasks acft
has a lower, equal or higher value than ac, the mean difference, and the p-value (not corrected for multiple tests).

Reading. acft's distance behaves much more like a metric: no negative weights, almost symmetric, fewer triangle
violations on 26 tasks (for example yacht: negative entries 77.8% to 0.0%, maximum asymmetry 2.416 to 0.000, zero-clipped
distances 5.0% to 0.0%, triangle violations 15.4% to 0.0%). Its explanations are more concentrated: the top 10 cases
hold 0.575 of the attention against 0.475, and the median number of cases holding 90% of the attention falls from 97.3
to 53.0 (50%: 14.7 to 6.7). But the fix does not make the distance decide which case is named: the top case is not the
nearest case more often under acft (+10.8 points, 18 tasks higher, p 0.080), so the per-case bias still decides the top
case, more so after the fix. The audit fixed the sign and scale of the distance, not the size of the bias relative to
it. The two cores name mostly different top cases (per-task overlap 0.038 to 0.671).

| explanation measure (final prediction = retrieval + pair-RF unless noted) | ac | acft |
|---|---|---|
| keep only the top 10 cases vs all cases: GMR (W/T/L) | 0.999 (6/12/11) | 1.002 (5/13/11) |
| keep only the top 5 cases vs all cases | 1.031 (5/6/18), Holm < 0.05 | 1.012 (4/7/18) |
| retrieval only, keep the top 10 cases vs all cases | 1.216 (5/2/22), Holm < 0.05 | 1.151 (4/4/21), Holm < 0.05 |
| delete the top 5 cases vs 5 random cases: W/T/L, mean d | 25/4/0, 0.070 | 26/3/0, 0.082 |
| delete the top 5 cases vs the 5 nearest cases by learned distance: W/T/L, mean d | 19/10/0, 0.021 | 22/7/0, 0.034 |

Rows: truncation and deletion tests of the explanations, 29 tasks, seeds 50–52, nothing retrained (source: the
2026-12-08 report, point 13). Truncation rows give the error of the truncated prediction against the full one (above 1:
truncation hurts). "d" is the change in the prediction when the top cases are deleted minus the change when the
comparison cases are deleted (positive: the named cases matter more); all deletion rows have Holm p below 0.001.
Columns: the two cores.

With pair-RF the 10 top cases give the same error as all cases on both cores (GMR 0.999 and 1.002). On acft keeping
only the top 5 is no longer detectably worse (1.012), whereas on ac it is (1.031, Holm < 0.05). Deleting the named
cases changes the prediction more than deleting random or nearest cases on both cores, with a slightly larger margin on
acft (d 0.082 and 0.034 against 0.070 and 0.021).

## 18. Per-case ablation of the ac core

| arm vs ac | retrieval only, all 29 | retrieval only, classification | retrieval only, regression | retrieval only, without Zebra | + pair-RF, all 29 | + pair-RF, classification | + pair-RF, regression | + pair-RF, without Zebra |
|---|---|---|---|---|---|---|---|---|
| nob: no per-case bias | 9/3/17, 0.974, 1.000 | 6/3/5, 0.932, 0.858 | 3/0/12, 1.015, 0.096 | 8/3/16, 0.976, 0.881 | 17/6/6, 0.957, 0.192 | 6/6/2, 0.940, 0.885 | 11/0/4, 0.974, 0.542 | 17/5/5, 0.951, 0.083 |
| shw: shared feature weights | 14/1/14, 1.010, 1.000 | 9/1/4, 1.006, 1.000 | 5/0/10, 1.014, 0.359 | 13/0/14, 0.996, 0.933 | 13/1/15, 1.024, 1.000 | 6/1/7, 1.050, 0.885 | 7/0/8, 1.001, 1.000 | 13/0/14, 0.995, 1.000 |
| wknn: both removed (soft kNN, learned metric) | 11/0/18, 1.027, 0.943 | 9/0/5, 0.949, 1.000 | 2/0/13, 1.105, 0.008 | 9/0/18, 1.052, 0.272 | 12/1/16, 1.011, 1.000 | 4/1/9, 1.052, 0.885 | 8/0/7, 0.975, 1.000 | 12/0/15, 0.982, 1.000 |
| knn: plain soft kNN, nothing learned | 1/0/28, 1.998, < 0.001 | 1/0/13, 2.016, 0.016 | 0/0/15, 1.982, < 0.001 | 1/0/26, 2.009, < 0.001 | 9/1/19, 1.050, 0.435 | 4/1/9, 1.114, 0.885 | 5/0/10, 0.994, 1.000 | 8/0/19, 1.103, 0.196 |

Rows: arms trained on the same code path as ac with some parameters frozen (bias fixed at 0, mixing coefficients fixed
at their initial values, or everything fixed); the knn arm's temperature was not tuned. Columns: each arm against ac
(retrieval only) or against ac + pair-RF, by scope, as W/T/L, GMR, Holm p. Point 1 of the report gave the "all 29"
columns.

Reading. Learning the distance matters: a soft kNN with nothing learned is about twice as bad in retrieval only (GMR
1.998). Removing only the per-case bias or only the per-case feature weights makes no detectable difference. Removing
both hurts regression in retrieval only (wknn 2/0/13, GMR 1.105, Holm 0.008), so in regression at least one of the two
should stay. With pair-RF all four arms tie with ac + pair-RF, even the plain soft kNN (GMR 1.050, Holm 0.435), and the
adapter gains most on the weakest core (knn + pair-RF vs knn: GMR 0.425). Removing the bias makes collapse worse (top
case collapsed 34.29% against 10.53%), as if the model used zero distances to single out cases when it has no bias;
shared weights cut collapse to 1.24% but have more negative weights (28.24%). Together with point 17: the bias changes
which case is named but contributes little to the error. Limits: the ablation was run on the unfixed ac, not on acft,
and no learning rate or temperature was re-tuned.

| pair-RF gain on each arm (arm + pair-RF vs the same arm, retrieval only) | ac | nob | shw | wknn | knn |
|---|---|---|---|---|---|
| all 29 | 16/4/9, 0.809, p 0.023 | 19/5/5, 0.796, p 0.001 | 16/5/8, 0.821, p 0.025 | 21/4/4, 0.797, p < 0.001 | 28/0/1, 0.425, p < 0.001 |
| regression (15) | 9/0/6, 0.937, p 0.208 | 11/0/4, 0.899, p 0.030 | 11/0/4, 0.925, p 0.022 | 12/0/3, 0.826, p 0.002 | 15/0/0, 0.470, p < 0.001 |

Rows: task scopes (classification is not recorded in the source table). Columns: the arm; each cell is W/T/L, GMR and
uncorrected p of the arm with pair-RF against the same arm in retrieval only (source: audit handoff, section 6.3).

Two further reference comparisons without correction (2026-12-08 report, point 16): in retrieval only the
learned-metric soft kNN beats the plain soft kNN on 28 of 29 tasks (wknn vs knn 28/0/1, GMR 0.5138), and on the 15
regression tasks it is worse than shared weights on every task (wknn vs shw 0/0/15, GMR 1.0905, p 0.0001). The adapter
gains on every arm (GMR 0.796–0.821 on the four learned cores), and most on the core with nothing learned.

## 19. Audit ablation pilot: coefficient grids

| term | \( \lambda \) | tabarena_363681 (cls) | zebra (cls) | car (reg) | body_fat (reg) | airfoil (reg) | median over pilot tasks |
|---|---|---|---|---|---|---|---|
| bias penalty | 0.01 | 0.0021 | 0.0093 | 0.0013 | 0.0053 | not in pilot | 0.0037 |
| bias penalty | 0.1 | 0.0121 | 0.0904 | 0.0128 | 0.0481 | not in pilot | 0.0304 |
| bias penalty | 1 | 0.0384 | 0.7680 | 0.0460 | 0.2786 | not in pilot | 0.1623 |
| bias penalty | 10 | 0.0870 | 4.0077 | 0.1711 | 0.5625 | not in pilot | 0.3668 |
| bias penalty | 100 | 0.4015 | 8.3109 | 0.4760 | 1.0269 | not in pilot | 0.7515 |
| locality loss | 0.01 | not in pilot | not in pilot | 0.0259 | 0.0450 | 0.0104 | 0.0259 |
| locality loss | 0.1 | not in pilot | not in pilot | 0.2795 | 0.3007 | 0.0600 | 0.2795 |
| locality loss | 1 | not in pilot | not in pilot | 1.4064 | 1.1740 | 0.5104 | 1.1740 |
| locality loss | 10 | not in pilot | not in pilot | 13.1376 | 10.3924 | 4.3874 | 10.3924 |

Rows: the two penalty terms and their candidate coefficients. Columns: the pilot tasks (largest and smallest task of
each type for the bias term; largest, smallest and median regression task for the locality term) and the median. Each
cell is the median over epochs 1–30 of the gradient-norm ratio ‖gradient of the penalty‖ / ‖gradient of the task loss‖
(bias: on the case-bias parameters; locality: on all parameters; first batch of each epoch),
one development seed (20), validation rows only. The ratios are rounded to 4 decimals from the recorded values.

Reading. The declared rule takes three consecutive decades starting at the smallest \( \lambda \) whose median ratio
reaches 0.01. That gave \( \lambda_b \in \{0.1, 1, 10\} \) and \( \lambda_{loc} \in \{0.01, 0.1, 1\} \); the locality
grid starts at the lowest pilot value (its ratio was already above 0.01). The ratios differ by more than an order of
magnitude between tasks (for example zebra against tabarena_363681), so one grid cannot fit every task. Phase 1 confirmed this: the selected
bias coefficient sat on a grid edge on 20 of 29 tasks and the locality coefficient on the lower edge on 7 of 15, which
is why phase 3 widened both grids and allowed 0.

## 20. Audit ablation, phase 1: each decision alone

| arm (A) vs B | decision | the audited choice helps if | retrieval only, all | retrieval only, classification | retrieval only, regression | + pair-RF, all | + pair-RF, classification | + pair-RF, regression |
|---|---|---|---|---|---|---|---|---|
| entx vs ac (reverse) | P1: Entmax15 at ac's \( \tau \) | GMR > 1 | 5/1/23, 1.157, 0.007 | 3/1/10, 1.161, 0.518 | 2/0/13, 1.153, 0.002 | 9/1/19, 1.063, 0.186 | 5/1/8, 1.097, 0.836 | 4/0/11, 1.032, 0.077 |
| msk vs ac (reverse) | P2: top-K mask, K = 10 | GMR > 1 | 5/3/21, 1.167, 0.010 | 3/3/8, 1.216, 0.652 | 2/0/13, 1.123, 0.002 | 14/1/14, 1.112, 0.554 | 6/1/7, 1.259, 0.836 | 8/0/7, 0.990, 0.804 |
| acg vs ac (add-one) | P4a: positive weights | GMR < 1 | 11/2/16, 1.096, 0.108 | 6/2/6, 1.153, 0.628 | 5/0/10, 1.045, 0.121 | 11/4/14, 0.996, 0.697 | 6/4/4, 0.976, 0.859 | 5/0/10, 1.016, 0.378 |
| gid vs acg (reverse, 21 tasks with \( S = 4 \)) | P4b: identical pattern initialisation | GMR > 1 | 11/0/10, 1.001, 0.919 | 5/0/5, 0.997, 1.000 | 6/0/5, 1.004, 0.765 | 4/3/14, 1.002, 0.396 | 3/3/4, 0.994, 1.000 | 1/0/10, 1.008, 0.084 |
| idd vs ac (add-one) | P5: leave-one-out by ID or distance | GMR < 1 | 9/10/10, 1.040, 0.601 | 5/7/2, 1.041, 0.628 | 4/3/8, 1.038, 0.142 | 8/11/10, 0.991, 0.948 | 4/8/2, 0.974, 0.465 | 4/3/8, 1.008, 0.547 |
| dloo vs idd (reverse, 10 tasks) | P5: leave-one-out by distance only | GMR > 1 | 0/9/1, 1.005, descriptive | 0/5/1, 1.008, descriptive | 0/4/0, 1.000, descriptive | 0/10/0, 1.000, descriptive | 0/6/0, 1.000, descriptive | 0/4/0, 1.000, descriptive |
| la vs ac (add-one, 15 regression tasks) | P6: locality loss in target units | GMR < 1 | 4/0/11, 1.008, 0.124 | not applicable | 4/0/11, 1.008, 0.124 | 10/0/5, 0.990, 0.697 | not applicable | 10/0/5, 0.990, 0.554 |
| acl vs ac (add-one, 14 classification tasks) | P7: log-space loss | GMR < 1 | 0/14/0, 1.000, not computable | 0/14/0, 1.000, not computable | not applicable | not run (acl equals ac) | not run | not applicable |
| bc vs ac (add-one) | P8: centred bias penalty, \( \lambda_b \) selected | GMR < 1 | 15/4/10, 0.956, 0.484 | 6/4/4, 0.918, 0.628 | 9/0/6, 0.993, 0.561 | 15/3/11, 0.961, 0.697 | 7/3/4, 0.932, 0.465 | 8/0/7, 0.988, 0.679 |

Rows: phase-1 arms, each one switch away from its comparator. "Add-one" arms add an audited choice to ac; "reverse"
arms remove an audited choice that ac already has. All arms run at the comparator's grid winner and temperature,
budget 300/40. acg and acl reuse the units of point 15; their Holm p here is within this study's families (acg 0.108
here, 0.090 in point 15). dloo vs idd has 10 tasks and is reported without Holm correction. Columns: W/T/L, GMR, Holm p
of A against B, by pipeline and task type.

Reading. Only two arms, both reverse (entx and msk), show a detectable effect, and only in retrieval only: Entmax15 at softmax's
temperature (GMR 1.157, Holm 0.007) and the top-K mask (GMR 1.167, Holm 0.010) are clearly worse, mainly on regression.
With pair-RF neither is detectable. Every add-one arm is "no detectable difference": positive weights (acg) lean worse
in retrieval only, the bias penalty (bc) leans better (GMR 0.956), leave-one-out by distance (idd) changes mostly
nothing (10 ties) and the locality loss is worse on 11 of 15 regression tasks but by a tiny ratio (1.008). The phase-1
comparisons are not fair to Entmax15 and to the mask: they ran at a temperature and K chosen for softmax without a mask.
Phase 3 corrects this. The diagnostics (point 22, last table) add one point against the stated reason for P5: excluding
cases by distance during training raises the share of test queries whose top case is collapsed, from 10.53% (ac) to
19.15% (idd), and to 52.28% with distance exclusion only (dloo, 10 tasks).

## 21. Audit ablation, phase 2: all decisions together, and one decision removed at a time

| arm (A) vs B | what A is | the audited choice helps if | retrieval only, all | retrieval only, classification | retrieval only, regression | + pair-RF, all | + pair-RF, classification | + pair-RF, regression |
|---|---|---|---|---|---|---|---|---|
| all vs ac (headline) | ALL: every audited choice | GMR < 1 | 13/3/13, 1.006, 1.000 | 9/3/2, 0.912, 0.068 | 4/0/11, 1.104, 0.096 | 16/3/10, 0.990, 0.877 | 8/3/3, 0.976, 0.495 | 8/0/7, 1.003, 0.804 |
| all vs acft (headline) | as above | GMR < 1 | 13/3/13, 0.983, 1.000 | 7/3/4, 0.900, 0.248 | 6/0/9, 1.067, 0.454 | 13/3/13, 1.017, 0.877 | 5/3/6, 1.058, 0.790 | 8/0/7, 0.981, 0.505 |
| all_g vs all | ALL with LeakyReLU weights (P4a removed) | GMR > 1 | 12/4/13, 1.017, 0.810 | 4/4/6, 0.987, 0.937 | 8/0/7, 1.046, 1.000 | 14/5/10, 0.992, 1.000 | 4/5/5, 1.003, 1.000 | 10/0/5, 0.982, 0.482 |
| all_tac vs all | ALL at ac's \( \tau \) (P11 removed) | GMR > 1 | 3/16/10, 1.065, 0.456 | 2/6/6, 1.181, 0.372 | 1/10/4, 0.967, 1.000 | 3/17/9, 1.026, 0.356 | 0/7/7, 1.066, 0.072 | 3/10/2, 0.990, 1.000 |
| all_i vs all | ALL with leave-one-out by ID only (P5 removed) | GMR > 1 | 8/18/3, 0.995, 0.456 | 3/10/1, 0.991, 0.803 | 5/8/2, 0.999, 0.947 | 7/20/2, 0.999, 0.304 | 1/12/1, 0.999, 1.000 | 6/8/1, 0.998, 0.168 |
| all_b vs all (15 regression tasks) | ALL without the bias penalty (P8 removed) | GMR > 1 | 10/0/5, 0.955, 0.456 | not run (classification cells equal acft) | 10/0/5, 0.955, 0.603 | 6/0/9, 1.018, 1.000 | not run | 6/0/9, 1.018, 1.000 |
| all_c vs all (15 regression tasks) | ALL without the locality loss (P6 removed) | GMR > 1 | 11/0/4, 0.970, 0.287 | not applicable | 11/0/4, 0.970, 0.287 | 6/0/9, 1.008, 1.000 | not applicable | 6/0/9, 1.008, 1.000 |
| all_m vs all | ALL with a top-K mask, K = 10 (P2 removed) | GMR > 1 | 9/1/19, 1.053, 0.738 | 3/1/10, 1.180, 0.803 | 6/0/9, 0.947, 1.000 | 14/2/13, 1.050, 1.000 | 4/2/8, 1.138, 0.519 | 10/0/5, 0.974, 0.416 |
| bp vs bc (form) | plain penalty \( \lambda_b \, \mathrm{mean}(b^2) \) instead of centred, same \( \lambda_b \) | GMR > 1 | 14/7/8, 1.005, 0.976 | 1/7/6, 1.019, 0.025 | 13/0/2, 0.992, 0.012 | 16/7/6, 0.997, 0.108 | 3/7/4, 0.998, 1.000 | 13/0/2, 0.996, 0.026 |
| ll vs la (form, 3 flagged regression tasks) | old locality term instead of target units, same \( \lambda_{loc} \) | GMR > 1 | 2/0/1, 1.111, descriptive | not applicable | 2/0/1, 1.111, descriptive | 3/0/0, 0.911, descriptive | not applicable | 3/0/0, 0.911, descriptive |

Rows: ALL is ac with every audited choice: positive weights, independent initialisation, softmax, no mask, leave-one-out
by ID or distance, log-space loss (classification), centred bias penalty and locality loss (regression) at the
coefficients selected in phase 1, at acft's temperature, budget 300/40. The leave-one-out rows remove one choice from
ALL; for them a GMR above 1 means the removed choice helps. The two form rows compare penalty forms at the same
coefficient; for them a GMR above 1 means the audited form helps. Columns: W/T/L, GMR, Holm p of A against B.

Reading. All audited choices together are level with ac and with acft (GMR 1.006 and 0.983, Holm 1.000), with and
without pair-RF. By task type ALL leans better on classification (GMR 0.912 against ac, Holm 0.068) and worse on
regression (4/0/11, GMR 1.104, Holm 0.096). Removing any one choice from ALL makes no detectable difference after Holm
correction (the uncorrected interaction contrasts follow the table). Two
directions stand out without being detectable: ALL at ac's temperature is worse on classification (GMR 1.181), and ALL
without the locality loss is better on regression in retrieval only (11/0/4, GMR 0.970), so the locality loss does not
help here. The penalty form matters in opposite directions: the centred form is better on classification (Holm 0.025)
and the plain form is better on regression (Holm 0.012 in retrieval only, 0.026 with pair-RF). ALL removes negative
weights (0.00%) and almost all collapsed top cases (1.19% against 10.53% for ac), but 30 of its 87 units reached the
epoch budget against 13 for ac.

| interaction contrast (reference, not corrected) | pipeline | tasks | mean | median | p |
|---|---|---|---|---|---|
| P4a: log(all_g/all) − log(ac/acg) | retrieval only | 29 | 0.1085 | 0.0296 | 0.016 |
| P4a: log(all_g/all) − log(ac/acg) | + pair-RF | 29 | −0.0118 | 0.0000 | 0.970 |
| P2: log(all_m/all) − log(msk/ac) | retrieval only | 29 | −0.1020 | −0.0376 | 0.066 |
| P2: log(all_m/all) − log(msk/ac) | + pair-RF | 29 | −0.0574 | −0.0110 | 0.274 |
| P5: log(all_i/all) − log(ac/idd) | retrieval only | 29 | 0.0341 | 0.0000 | 0.936 |
| P5: log(all_i/all) − log(ac/idd) | + pair-RF | 29 | −0.0100 | 0.0000 | 0.647 |

Rows: for three decisions, the effect of the decision inside ALL minus its effect alone, per task, as log error ratios;
a positive value means the audited choice does better inside ALL than alone. Columns: mean and median over tasks and
the uncorrected Wilcoxon p.

The P4a contrast is the evidence that positive weights cost accuracy alone (acg) but not inside ALL: in retrieval only
the difference is detectable without correction (mean 0.1085, p 0.016); with pair-RF there is none (p 0.970). The mask
and leave-one-out contrasts show no detectable interaction.

## 22. Audit ablation, phase 3: fair re-test

| arm (A) vs B | what A changes | the audited choice helps if | retrieval only, all | retrieval only, classification | retrieval only, regression | + pair-RF, all | + pair-RF, classification | + pair-RF, regression |
|---|---|---|---|---|---|---|---|---|
| acg_t vs ac | positive weights, \( \tau \) re-selected | GMR < 1 | 10/3/16, 1.034, 0.316 | 6/3/5, 1.040, 0.929 | 4/0/11, 1.029, 0.035 | 13/5/11, 0.971, 0.942 | 6/5/3, 0.924, 1.000 | 7/0/8, 1.018, 0.459 |
| acg_lb vs ac_lb | positive weights, both at 600/60 | GMR < 1 | 9/2/18, 1.099, 0.040 | 6/2/6, 1.160, 0.622 | 3/0/12, 1.044, 0.005 | 11/3/15, 1.031, 0.942 | 5/3/6, 1.051, 1.000 | 6/0/9, 1.013, 0.459 |
| entx_t vs ac (reverse) | Entmax15, \( \tau \in \{0.5, 1, 2, 4\} \times \tau_{ac} \) | GMR > 1 | 13/0/16, 0.969, 1.000 | 7/0/7, 0.899, 1.000 | 6/0/9, 1.038, 0.779 | 19/1/9, 0.985, 0.494 | 8/1/5, 0.984, 1.000 | 11/0/4, 0.986, 0.406 |
| entx_tw vs ac (reverse) | Entmax15, \( \tau \in \{2, 4, 8, 16, 32\} \times \tau_{ac} \) | GMR > 1 | 16/0/13, 0.998, 1.000 | 7/0/7, 0.994, 1.000 | 9/0/6, 1.001, 0.779 | 11/3/15, 0.987, 0.927 | 6/3/5, 0.975, 1.000 | 5/0/10, 0.999, 0.890 |
| msk_t vs ac (reverse) | top-K mask, \( \tau \) and \( K \in \{5, 10, 20\} \) re-selected | GMR > 1 | 8/2/19, 1.076, 0.042 | 4/2/8, 1.117, 0.456 | 4/0/11, 1.040, 0.106 | 15/2/12, 1.019, 0.494 | 7/2/5, 1.060, 1.000 | 8/0/7, 0.982, 0.406 |
| all_lb vs ac_lb | ALL, both at 600/60 | GMR < 1 | 12/1/16, 0.992, 0.891 | 9/1/4, 0.889, 0.186 | 3/0/12, 1.100, 0.065 | 15/3/11, 1.003, 1.000 | 6/3/5, 1.009, 1.000 | 9/0/6, 0.998, 1.000 |
| all_fin vs ac_lb | ALL, \( \tau \) then \( \lambda \) re-selected (0 allowed), 600/60 | GMR < 1 | 14/2/13, 0.927, 0.828 | 8/2/4, 0.848, 0.186 | 6/0/9, 1.007, 0.842 | 14/4/11, 0.995, 1.000 | 6/4/4, 1.003, 1.000 | 8/0/7, 0.987, 1.000 |
| all_fin vs ac | as above, against ac at 300/40 | GMR < 1 | 15/3/11, 0.912, 0.454 | 8/3/3, 0.824, 0.186 | 7/0/8, 1.002, 0.842 | 15/5/9, 0.986, 1.000 | 6/5/3, 0.986, 1.000 | 9/0/6, 0.986, 1.000 |
| reference: ac_lb vs ac | budget alone | - | 8/19/2, 0.984, p 0.047 | 3/10/1, 0.972, p 0.144 | 5/9/1, 0.995, p 0.075 | 7/20/2, 0.991, p 0.086 | 3/11/0, 0.983, p 0.109 | 4/9/2, 0.999, p 0.463 |
| reference: acg_lb vs acg | budget alone | - | 8/14/7, 0.986, p 0.589 | 3/7/4, 0.977, p 0.672 | 5/7/3, 0.995, p 0.263 | 10/13/6, 1.026, p 0.393 | 4/6/4, 1.059, p 0.944 | 6/7/2, 0.996, p 0.036 |
| reference: all_lb vs all | budget alone | - | 13/15/1, 0.970, p 0.004 | 5/9/0, 0.947, p 0.043 | 8/6/1, 0.992, p 0.066 | 8/16/5, 1.005, p 0.552 | 1/10/3, 1.017, p 0.465 | 7/6/2, 0.994, p 0.038 |
| reference: acg_t vs acg | \( \tau \) alone | - | 14/13/2, 0.943, p 0.002 | 8/5/1, 0.902, p 0.011 | 6/8/1, 0.984, p 0.043 | 9/14/6, 0.975, p 0.211 | 5/6/3, 0.947, p 0.161 | 4/8/3, 1.002, p 0.866 |
| reference: acf vs acft | \( \tau \) alone, all fixes on (P11) | - | 3/15/11, 1.065, p 0.009 | 2/5/7, 1.127, p 0.038 | 1/10/4, 1.010, p 0.080 | not recorded | not recorded | not recorded |
| reference: acf vs acg | the fixes other than positive weights, at \( \tau_{ac} \) (P5 in the glocal context) | - | 6/18/5, 0.995, p 0.594 | 2/10/2, 0.990, p 1.000 | 4/8/3, 1.000, p 0.499 | not recorded | not recorded | not recorded |
| reference: entx_t vs entx | \( \tau \) alone | - | 23/2/4, 0.837, p < 0.001 | 10/1/3, 0.774, p 0.023 | 13/1/1, 0.901, p 0.002 | 21/4/4, 0.926, p 0.003 | 8/3/3, 0.897, p 0.155 | 13/1/1, 0.955, p 0.002 |
| reference: entx_tw vs entx | wider \( \tau \) grid against no re-selection | - | 23/0/6, 0.862, p 0.003 | 10/0/4, 0.856, p 0.149 | 13/0/2, 0.869, p 0.001 | 20/2/7, 0.928, p 0.029 | 8/2/4, 0.888, p 0.308 | 12/0/3, 0.967, p 0.026 |
| reference: entx_tw vs entx_t | wider \( \tau \) grid against the first grid | - | 16/7/6, 1.030, p 0.140 | 7/3/4, 1.105, p 0.534 | 9/4/2, 0.964, p 0.091 | 9/8/12, 1.002, p 0.322 | 5/4/5, 0.991, p 0.878 | 4/4/7, 1.013, p 0.155 |
| reference: msk_t vs msk | \( \tau \) and K alone | - | 17/4/8, 0.923, p 0.107 | 6/2/6, 0.919, p 0.753 | 11/2/2, 0.927, p 0.007 | 14/5/10, 0.917, p 0.083 | 8/3/3, 0.842, p 0.060 | 6/2/7, 0.992, p 0.507 |
| reference: all_t vs all_lb | \( \tau \) alone, inside ALL | - | 6/15/8, 0.959, p 0.594 | 2/10/2, 0.993, p 1.000 | 4/5/6, 0.929, p 0.508 | 6/15/8, 1.006, p 0.875 | 2/10/2, 1.021, p 0.715 | 4/5/6, 0.992, p 0.959 |
| reference: all_fin vs all_t | \( \lambda \) alone, inside ALL | - | 17/5/7, 0.973, p 0.040 | 5/5/4, 0.961, p 0.441 | 12/0/3, 0.985, p 0.026 | 12/7/10, 0.986, p 0.274 | 4/7/3, 0.974, p 0.208 | 8/0/7, 0.998, p 0.804 |
| reference: all_fin vs all_lb | \( \tau \) and \( \lambda \) together, inside ALL | - | 17/5/7, 0.934, p 0.063 | 5/5/4, 0.955, p 0.594 | 12/0/3, 0.915, p 0.035 | 12/7/10, 0.992, p 0.394 | 4/7/3, 0.994, p 0.484 | 8/0/7, 0.990, p 0.679 |

Rows: phase-3 arms against their controls, then reference rows that isolate the budget, the temperature or the
coefficients (uncorrected p). "_lb" arms use 600 epochs with patience 60; the others 300/40. Unless stated, \( \tau \)
is re-selected over \( \{0.5, 1, 2, 4\} \times \tau_{ac} \) (all_t also tries \( \tau_{acft} \)). all_fin selects
\( \lambda_b \in \{0, 0.01, 0.1, 1, 10, 100\} \) and, on regression, jointly \( \lambda_{loc} \in \{0, 0.001, 0.01, 0.1,
1\} \), at all_t's temperature. Every selection: screen at 60/15 on development seeds 20/21, 3 finalists refitted at the
arm's budget, lowest validation error wins. Phase 3 was declared after phases 1–2 had been seen, and entx_tw after
entx_t's selections had been seen. The acf rows reuse the units of point 15 (retrieval only; no pair-RF comparison is
recorded for them). Columns: W/T/L, GMR, Holm p (or uncorrected p) of A against B. The entx_t, entx_tw and msk_t rows
are reverse rows: GMR above 1 means the audited choice (softmax, no mask) is better.

What the grids selected: entx_t picked the top of its grid (4×) on 22 of 29 tasks; entx_tw picked an interior value on
20 tasks, the lower edge (2×) on 5 and the upper edge (32×) on 4. msk_t picked K = 20 on 17 tasks, 10 on 7 and 5 on 5.
acg_t picked 0.5× on 10 tasks, 1× on 10, 2× on 8 and 4× on 1. all_fin picked \( \lambda_b = 0 \) on 6 of 29 tasks (1
classification, 5 regression) and \( \lambda_{loc} = 0 \) on 6 of 15 regression tasks.

Reading.

- **Entmax15 (P1).** Its phase-1 deficit came from the temperature: with its own temperature it ties softmax (entx_t
  GMR 0.969, entx_tw 0.998), and re-selecting \( \tau \) alone is worth GMR 0.837 to Entmax15. On the wider grid it
  still picks an edge on 9 of 29 tasks. On the 19 raw-input tasks with pair-RF, entx_t is better than softmax (14/1/4,
  GMR 0.943, Holm 0.025; see the next table). The accuracy evidence therefore does not prefer either normaliser; softmax keeps
  every case positive and needs no temperature shift (entx_tw's selected \( \tau \) averaged 12.60 against 0.97 for ac).
- **Mask (P2).** The mask stays worse in retrieval only after K and \( \tau \) are re-selected (GMR 1.076, Holm
  0.042; without Zebra 1.113, Holm 0.019); with pair-RF there is no detectable difference over all 29 tasks, but on the
  19 raw-input tasks msk_t + pair-RF is better than ac + pair-RF (12/1/6, GMR 0.926, Holm 0.025; see the next table).
  Dropping the mask is supported in retrieval only.
- **Positive weights (P4a).** With its own temperature acg_t is level overall but worse on regression in retrieval only
  (4/0/11, GMR 1.029, Holm 0.035); with the larger budget the cost is detectable overall (acg_lb, GMR 1.099, Holm 0.040)
  and on regression (Holm 0.005), and also on the 20 legacy tasks (acg_t Holm 0.049, acg_lb Holm 0.048) and the 19
  raw-input tasks (acg_lb Holm 0.014). With pair-RF the cost disappears. The larger budget does not remove it, so
  under-training is not the explanation. Re-selecting \( \tau \) is worth GMR 0.943 to the positive weights (acg_t vs
  acg, p 0.002), and keeping ac's \( \tau \) costs all fixes together GMR 1.065 (acf vs acft, 3/15/11, p 0.009; legacy
  1.063). The fixes other than positive weights change nothing at ac's \( \tau \) (acf vs acg 6/18/5, GMR 0.995).
- **All together (ALL).** With temperature and coefficients re-selected, all_fin is not detectably different from ac
  (GMR 0.912 in retrieval only, Holm 0.454; 0.986 with pair-RF). On classification it leans better (0.824 against
  ac) but not detectably (Holm 0.186); on regression it is level (1.002). At the larger budget
  without re-selection, ALL is behind on regression (all_lb 3/0/12, GMR 1.100, Holm 0.065). Re-selecting \( \tau \)
  and then the coefficients (with 0 allowed) together removes the regression deficit (all_fin vs all_lb on regression
  12/0/3, GMR 0.915, p 0.035). Of the two steps, only the coefficient step is consistent across tasks (all_fin vs all_t
  12/0/3, GMR 0.985, p 0.026); the \( \tau \) step has the larger GMR change (all_t vs all_lb 4/5/6, GMR 0.929) but is
  not consistent (p 0.508).
- **Budget.** The larger budget alone helps a little and mainly with ties (ac_lb vs ac 8/19/2, GMR 0.984; all_lb vs all
  13/15/1, GMR 0.970).

Holm-significant results in the other task scopes (phases 1–3). The tables above give the scopes all, classification and
regression; the ablation also reports legacy (20 tasks), transfer (9), without Zebra (27), raw-input tasks (19),
MLP-embedding tasks (10), \( S = 4 \) (21) and \( S = 1 \) (8). Transfer, MLP-embedding and \( S = 1 \) rows are
descriptive and never Holm-corrected. Every row below with Holm p under 0.05:

| decision | A vs B | pipeline | scope | W/T/L | GMR | Holm p | reading in the source |
|---|---|---|---|---|---|---|---|
| P1 | entx vs ac (reverse) | retrieval only | without Zebra (27) | 4/1/22 | 1.209 | 0.002 | the audited choice helps |
| P1 | entx vs ac (reverse) | retrieval only | raw-input (19) | 3/0/16 | 1.137 | 0.021 | the audited choice helps |
| P1 | entx vs ac (reverse) | retrieval only | \( S = 4 \) (21) | 4/1/16 | 1.168 | 0.024 | the audited choice helps |
| P1 | entx_t vs ac (reverse) | + pair-RF | raw-input (19) | 14/1/4 | 0.943 | 0.025 | the audited choice hurts |
| P2 | msk vs ac (reverse) | retrieval only | without Zebra (27) | 4/3/20 | 1.223 | 0.002 | the audited choice helps |
| P2 | msk vs ac (reverse) | retrieval only | \( S = 4 \) (21) | 4/2/15 | 1.111 | 0.048 | the audited choice helps |
| P2 | msk_t vs ac (reverse) | retrieval only | without Zebra (27) | 7/2/18 | 1.113 | 0.019 | the audited choice helps |
| P2 | msk_t vs ac (reverse) | + pair-RF | raw-input (19) | 12/1/6 | 0.926 | 0.025 | the audited choice hurts |
| P4a | acg_t vs ac (add-one) | retrieval only | legacy (20) | 5/3/12 | 1.075 | 0.049 | the audited choice hurts |
| P4a | acg_lb vs ac_lb (add-one) | retrieval only | legacy (20) | 5/2/13 | 1.139 | 0.048 | the audited choice hurts |
| P4a | acg_lb vs ac_lb (add-one) | retrieval only | raw-input (19) | 6/0/13 | 1.138 | 0.014 | the audited choice hurts |
| P8 | bp vs bc (form) | + pair-RF | legacy (20) | 11/7/2 | 0.991 | 0.023 | the audited choice hurts |

Rows: every comparison outside the scopes all, classification and regression whose Holm p is below 0.05; no other
decision (P4b, P5, P6, P11, ALL) has one. Columns: as in the tables above; "reading" is the source's label for the
audited choice.

Two of these rows go against the audited choice with pair-RF: on the 19 raw-input tasks, Entmax15 with its own
\( \tau \) and the re-selected mask each do better than softmax without a mask (Holm 0.025). In retrieval only the
picture is the same as over all tasks: Entmax15 at softmax's \( \tau \) and the mask are worse, and positive weights cost
accuracy.

| arm | negative weight entries | top case collapsed (test) | zero true-class mass (test) | effective neighbours (median) | units at the epoch budget |
|---|---|---|---|---|---|
| ac | 20.01% | 10.53% | not recorded | 124.9 | 13 of 87 |
| idd | 19.20% | 19.15% | 0.00% | 127.4 | 9 of 87 |
| dloo | 8.93% | 52.28% | 0.00% | 286.8 | 6 of 30 |
| entx | 10.05% | 24.59% | 1.43% | 16.3 | 2 of 87 |
| msk | 14.10% | 18.42% | 1.09% | 8.5 | 7 of 87 |
| gid | 0.00% | 0.00% | 0.00% | 105.5 | 18 of 63 |
| bc | 19.22% | 27.28% | 0.00% | 120.8 | 17 of 87 |
| la | 18.88% | 2.19% | not applicable | 112.5 | 9 of 45 |
| bp | 19.92% | 25.97% | 0.00% | 121.6 | 18 of 87 |
| ll | 26.33% | 0.92% | not applicable | 28.5 | 3 of 9 |
| all | 0.00% | 1.19% | 0.00% | 113.7 | 30 of 87 |
| all_g | 18.28% | 11.75% | 0.00% | 121.9 | 7 of 87 |
| all_tac | 0.00% | 1.19% | 0.00% | 124.1 | 31 of 87 |
| all_i | 0.00% | 0.00% | 0.00% | 113.6 | 30 of 87 |
| all_b | 0.00% | 0.00% | not applicable | 77.3 | 10 of 45 |
| all_c | 0.00% | 1.29% | not applicable | 139.9 | 15 of 45 |
| all_m | 0.00% | 0.00% | 2.11% | 8.2 | 9 of 87 |
| ac_lb | 20.69% | 10.62% | 0.00% | 123.2 | 7 of 87 |
| acg_lb | 0.00% | 0.43% | 0.00% | 100.2 | 10 of 87 |
| all_lb | 0.00% | 0.00% | 0.00% | 111.2 | 10 of 87 |
| acg_t | 0.00% | 0.04% | 0.00% | 89.1 | 27 of 87 |
| entx_t | 10.15% | 8.26% | 0.42% | 54.2 | 7 of 87 |
| msk_t | 14.63% | 6.01% | 1.90% | 11.8 | 4 of 87 |
| all_t | 0.00% | 0.00% | 0.00% | 82.7 | 13 of 87 |
| all_fin | 0.00% | 0.71% | 0.00% | 92.1 | 11 of 87 |
| entx_tw | 18.08% | 5.02% | 0.28% | 126.6 | 10 of 87 |

Rows: the control and every phase-1, phase-2 and phase-3 arm. Columns: diagnostics as means over the arm's units
(source: the P12 diagnostics table of the ablation; neighbours rounded to one decimal). Zero true-class mass concerns
classification; the source gives no value for ac and none for the regression-only arms ("not applicable").

Diagnostics. Every arm with positive weights has no negative entries. Distance exclusion raises collapsed top cases
(idd 19.15%, dloo 52.28%, against 10.53% for ac), and so do the two bias penalties (bc 27.28%, bp 25.97%) and Entmax15
at ac's \( \tau \) (24.59%). Only the masked and Entmax15 arms give some test queries zero mass on the true class (msk
1.09%, msk_t 1.90%, all_m 2.11%, entx 1.43%), and in training all_m leaves out 5.86 training queries on average at
its best epoch. The masked arms vote with 8.2–11.8 effective neighbours against 113.7 for ALL.

## 23. Case-based CDH pilot: top-K mask against full softmax

| method | setting (both tiers) | Yacht RMSE | Diabetes RMSE | Iris error | Zebra Special error |
|---|---|---|---|---|---|
| retrieval only | mask (cb1) | 0.1150 | 0.7658 | 7.78% | 28.03% |
| retrieval only | full softmax (cb2) | 0.0903 | 0.7367 | 6.67% | 39.39% |
| CB-CDH, fixed Euclidean metric | mask (cb1) | 0.1285 | 0.7622 | 5.56% | 5.30% |
| CB-CDH, fixed Euclidean metric | full softmax (cb2) | 0.3734 | 0.7570 | 6.67% | 35.61% |
| CB-CDH, shared metric | mask (cb1) | 0.1151 | 0.7917 | 5.56% | 18.94% |
| CB-CDH, shared metric | full softmax (cb2) | 0.0907 | 0.7607 | 6.67% | 31.82% |
| CB-CDH, independent metric | mask (cb1) | 0.1120 | 0.7779 | 5.56% | 12.88% |
| CB-CDH, independent metric | full softmax (cb2) | 0.0887 | 0.7541 | 6.67% | 21.97% |
| CB-CDH, calibrated (cb3 redesign) | full softmax | 0.0699 | 0.7390 | 5.56% | 5.30% |
| same-core pair-RF refit | full softmax | 0.1860 | 0.7474 | 6.67% | 0.00% |

Rows: Heuzi's two-tier case-based case-difference heuristic (CB-CDH: a second NN-kNN retrieves stored case pairs and
uses their answer differences to correct each retrieved case). cb1 reuses recorded masked first-tier checkpoints (am1,
3 or 10 neighbours) and masks both tiers (second tier: up to 8 adaptation neighbours, temperature 0.25); cb2 retrains
the first tier from initialisation with full softmax and uses full softmax in both tiers. So the two differ in the mask
on both tiers and in how the first tier was trained. The last two rows are from the later cb3 study on the full-softmax
first tier. Fixed
metric: unweighted Euclidean distance; shared: the first tier's frozen feature weights; independent: its own weights.
Columns: 4 datasets, mean over seeds 40–42 (Heuzi's seeds, on splits seen before); regression RMSE on the recorded
target scale. These units ran outside our 29-task protocol; their result files are not on our side, only the numbers
in Heuzi's report.

Reading. Full softmax made retrieval better on 3 of 4 datasets (Yacht 0.1150 to 0.0903, Diabetes 0.7658 to 0.7367,
Iris 7.78% to 6.67%) and worse on Zebra Special (28.03% to 39.39%). It also changed what the second tier needs: with
every pair voting, an unweighted distance no longer separates useful from useless pairs (Yacht 0.3734, Zebra Special
35.61%), so the second tier's metric must be learned. Heuzi's cb3 redesign (a 36-combination validation grid over pair
midpoint weight, bank composition, feature scaling and temperature, where Zebra Special selected temperature 0.05, plus
five correction strengths from 0 to 1) brought full-softmax CB-CDH back (Zebra Special 5.30%, Yacht 0.0699). On the four further datasets of cb4 (Wine, Balance, Body Fat, Energy Efficiency) there is no
masked arm. Four datasets and 3 seeds make this a hint only.

## 24. Case-based CDH on our 29 tasks

| CB-CDH (calibrated) vs | all 29: W/T/L, GMR, Holm p | classification (14) | regression (15) | without Zebra (27) |
|---|---|---|---|---|
| retrieval only | 18/3/8, 0.829, 0.070 | 10/1/3, 0.711, 0.198 | 8/2/5, 0.957, 0.428 | 16/3/8, 0.936, 0.204 |
| pair-RF | 12/1/16, 1.025, 1.000 | 6/1/7, 1.027, 0.917 | 6/0/9, 1.023, 0.718 | 12/0/15, 0.999, 1.000 |
| the earlier all-case model with its own neural adapter | 13/2/14, 0.877, 1.000 | 9/2/3, 0.755, 0.312 | 4/0/11, 1.008, 0.428 | 11/2/14, 0.991, 1.000 |
| ExtraTrees directly on the inputs (no cases) | 17/1/11, 0.874, 0.289 | 8/1/5, 0.784, 0.312 | 9/0/6, 0.967, 0.718 | 15/1/11, 0.957, 0.744 |

Rows: what CB-CDH with Heuzi's calibrated policy (cb3/cb4 validation grid, 10 anchor cases, settings chosen on
validation, test once) is compared with. The first tier is the recorded all-case retrieval, frozen. Columns: task
scopes, seeds 50–52.

Reading. CB-CDH beats retrieval only on most tasks (18/3/8, GMR 0.829) but not detectably (Holm 0.070), and its edge
shrinks without Zebra (GMR 0.936). It is level with pair-RF (GMR 1.025). pair-RF's large loss on Yacht in Heuzi's pilot
(0.1860) does not appear here (ac + pair-RF on yacht 0.0810, audit handoff, per-task table of the pair-RF study); the two use different forest recipes and cores.
CB-CDH fits the CBR story better (cases correct cases) at the same accuracy. Limits: the first tier is the unfixed ac,
and the second tier does not use the positive-weight fix; CB-CDH has not been run on acft.

## 25. Which audit choices the later cores keep (from the code, no experiment)

| audit decision | ac | acft | wide2 | be |
|---|---|---|---|---|
| P1 softmax, not Entmax15 | softmax | softmax | softmax of score / \( \tau \) | softmax per member; prediction uses the mean attention over members |
| P2 no pre-attention top-K mask | no mask | no mask | no mask; in training the candidates are the batch plus a random sample of the other cases (ModernNCA's sampling), not a top-K | as wide2 |
| P4a positive feature weights | no: LeakyReLU weights, can be negative | yes: softmax mixing × softplus patterns, mean one | not applicable: no per-case feature weights; Euclidean distance between learned embeddings, non-negative and symmetric by construction | as wide2 |
| P4b independent pattern initialisation | yes | yes | not applicable (no patterns) | not applicable; members differ by random-sign input adapters |
| P5 leave-one-out by ID or distance | ID only | ID or distance below \( 10^{-8} \) | ID only; distance exclusion is refused | as wide2 |
| P6 regression locality loss | none | none | none: regression loss is the MSE of the weighted label | as wide2 |
| P7 log-space class loss | no: mass floored at \( 10^{-8} \) | yes | switch: default "mnca" = negative log of (mixture + \( 10^{-7} \)), a floored form; "exact" = log space | as wide2 |
| P8 centred case-bias penalty | none | centred, coefficient 0 (inactive) | none; the per-case bias itself is a switch, off by default, trained by its own Adam step without decay | as wide2 |
| P11 re-selected temperature | grid winner | re-selected after the fixes | fixed (a grid value) or learned, a switch | as wide2 |

Rows: the audit decisions that concern the core's model and training (P3, P9, P10, P12, P13 are left out: they are
selection rules, data handling or diagnostics). Columns: the four cores. ac and acft are as recorded in the audit
experiments; wide2 and be are read from their model code, where each switch defaults to ModernNCA's choice. Which value
of the class-loss and case-bias switches each selected be configuration used is not recorded in the sources read here.

Reading. The later cores keep softmax, no pre-attention mask and leave-one-out by ID. They avoid the weight-sign
problem not by the audit's fix but by dropping per-case feature weights altogether: a Euclidean distance between
embeddings cannot be negative. They do not keep the distance part of leave-one-out, the bias penalty or the locality
loss, and their default class loss is the floored form the audit replaced (with \( 10^{-7} \) instead of \( 10^{-8} \)).
The audit's analysis of per-case weights therefore does not carry over to be; its findings on the mask, the normaliser
and the temperature do.

## 26. Closing reading of the audit evidence

| decision | main evidence (point) | reading |
|---|---|---|
| P1 softmax, not Entmax15 | Entmax15 at softmax's \( \tau \): GMR 1.157, Holm 0.007 (20); with its own \( \tau \): 0.969 and 0.998, no detectable difference over all tasks (22); with pair-RF on the 19 raw-input tasks entx_t is better than softmax (14/1/4, GMR 0.943, Holm 0.025) (22) | neutral on accuracy overall, against softmax on raw-input tasks with pair-RF; softmax is simpler and needs no temperature shift |
| P2 no pre-attention mask | probe: zero-probability queries and unreached cases only with the mask (14); msk 1.167, Holm 0.010 (20); msk_t 1.076, Holm 0.042, without Zebra 1.113, Holm 0.019 (22); with pair-RF no detectable difference over all tasks, but on the 19 raw-input tasks msk_t is better (12/1/6, GMR 0.926, Holm 0.025) (22); full softmax better on 3 of 4 pilot datasets (23) | supported in retrieval only; against with pair-RF on raw-input tasks |
| P4a positive feature weights | removes negative weights and collapsed top cases, cleaner metric and more concentrated explanations (15, 17); costs accuracy in retrieval only on regression (acg_t Holm 0.035, acg_lb Holm 0.040 overall and 0.005 on regression), on legacy tasks (Holm 0.049, 0.048) and on raw-input tasks (acg_lb Holm 0.014) (22); no detectable cost with pair-RF; inside ALL the cost is smaller than alone (interaction contrast mean 0.1085, p 0.016 in retrieval only, uncorrected) (21) | costs accuracy in retrieval only, neutral with pair-RF; gains interpretability |
| P4b independent pattern initialisation | gid vs acg 1.001, Holm 0.919 (20) | neutral |
| P5 leave-one-out by ID or distance | idd 1.040, Holm 0.601; all_i 0.995, mostly ties (20, 21); development seeds, probe rule: acd vs ac 8/4/5, GMR 0.9587, 17 tasks, kept (point 4 of the 2026-12-15 report); idd raises collapsed top cases from 10.53% to 19.15% (22) | neutral on accuracy; does not reduce collapse on its own |
| P6 locality loss in target units | la 1.008, Holm 0.124, worse on 11 of 15; ALL without it better on 11 of 15 (GMR 0.970, Holm 0.287); selected 0 on 6 of 15 when 0 was allowed (21, 22) | neutral, leaning against |
| P7 log-space class loss | identical to ac on all 14 tasks (15, 20) | neutral on the all-case core (it matters only with a mask) |
| P8 centred bias penalty | bc 0.956, Holm 0.484; all_b 0.955, Holm 0.456; centred form better on classification (Holm 0.025), plain form better on regression (Holm 0.012) (20, 21); selected 0 on 6 of 29 (22) | neutral overall; the better form depends on the task type |
| P11 re-select \( \tau \) | acf → acft brings the fixes from GMR 1.090 to 1.024 (15); acf vs acft directly: 3/15/11, GMR 1.065, p 0.009 (22); worth 0.837 to Entmax15 (22); all_tac 1.065, Holm 0.456 (21) | supported as a procedure whenever the parametrisation changes |
| P3, P9, P10, P12, P13 | not trained; P9 and P10 already hold in the code | no accuracy evidence |
| all together | all vs ac 1.006 (21); all_fin vs ac 0.912, Holm 0.454 in retrieval only, 0.986 with pair-RF (22) | no detectable difference from ac |

Rows: each audit decision and the combination. Columns: the main numbers (GMR of the arm against its comparator, with
the direction stated in the point) and the reading.

Reading. The evidence supports dropping the top-K mask in retrieval only and re-selecting the temperature after a change
of parametrisation. With pair-RF the picture is not the same: on the 19 raw-input tasks, Entmax15 with its own
temperature and the re-selected mask each do better than the audited choice (Holm 0.025 each). Softmax against Entmax15, independent initialisation, leave-one-out by distance, the log-space loss and
the bias penalty are neutral on accuracy. The positive-weight fix costs accuracy on regression in retrieval only and is
neutral with pair-RF; its benefit is a cleaner distance and more concentrated explanations, while the bias, not the
distance, still decides the named case. The locality loss shows no benefit. All audited choices together, with their
temperature and coefficients re-selected, give a cleaner model at the same accuracy as ac, at the cost of longer
training (all_fin ran 267 epochs on average against 146 for ac) and an extra selection grid.

Options for the PI (the choice is the PI's):

- **A. Make ALL with re-selection (all_fin) the default for the all-case core.** Same accuracy as ac, a metric
  distance, no collapsed neighbours, and an answer to a reviewer who checks the mathematics. Costs: about 1.8 times the
  epochs, a coefficient grid per task, and a small regression cost in retrieval only if the coefficients are not
  re-selected.
- **B. Keep ac as the default and report the audit as a robustness check.** The paper would state that the audited
  choices change no accuracy result (points 15, 21, 22) and that the masked-model failure modes are absent in the
  all-case model (point 14).
- **C. Adopt only the supported subset.** No mask and softmax (already in every core), re-selected temperature, and
  leave the per-case-weight fix, the penalties and the locality loss off.
- In all three cases the later core be already keeps softmax, no mask and leave-one-out by ID, and has no per-case
  feature weights, so the per-case-weight decisions matter only if an ac-type core stays in the paper.

# TODO

Open on the audit side:

- The per-case ablation (point 18) has not been repeated on the audit-fixed core.
- CB-CDH has not been run on acft, and its second tier has not used the positive-weight fix.
- Insertion and retain have not been run on an audit-fixed core.
- Phase 3 used one coordinate pass (temperature, then coefficients) and did not re-select the control at 600/60, the
  learning rate or the number of patterns \( S \).
- Entmax15 still picks an edge of the wider temperature grid on 9 of 29 tasks.
- The five gradient-audit items (P13) concern code shared with the published Table 1 and were left unchanged.
- The 4-dataset mask-against-full-softmax pilot (point 23) has no 29-task retrained counterpart except the msk arms of
  the ablation.

Decisions needed from the PI:

- Whether the audited choices become the default for the all-case core (options A, B, C of point 26).
- Whether the paper's ac-type model, if any, is ac or the audit-fixed version (acft or all_fin).
- Whether the reuse stage is pair-RF or CB-CDH (point 24: same accuracy, CB-CDH closer to the CBR story).
- Whether the audit appears in the paper as a robustness section.
