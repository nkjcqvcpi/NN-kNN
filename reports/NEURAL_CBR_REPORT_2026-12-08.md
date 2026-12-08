# NN-kNN Neural CBR weekly report, 2026-12-08

Covers the work from Tuesday 2026-12-01 to Tuesday 2026-12-08. Results of the previous report (2026-12-01) are not
repeated; they are named only where a new result changes them.

**Every result below is exploratory.** The settings were chosen by us, not by the PI. Each experiment uses 3 seeds:
evaluation seeds 50-52, and seeds 30-32 for the retain experiments. Nothing here is a confirmed result.

Terms used throughout:

- **NN-kNN**: a neural network that predicts from stored training cases. Each case gets an attention weight from
  score = bias - learned distance, and the prediction is the attention-weighted vote of the cases.
- **All-case model**: every stored case votes (no top-K mask). **Masked model**: only the top K cases vote.
- **ac**: the recorded all-case core (control, trained as before). **acft**: the audit-fixed all-case core (all fixes
  of the 2026-12-03 audit, temperature re-selected on development seeds). Other fix arms are defined in point 5.
- **F**: the all-case core trained jointly with its neural adapter (NN-CDH, neural case-difference heuristic), the
  model of the earlier main table. **Retrieval only**: the core's prediction with no adaptation.
- **pair-RF**: Heuzi's adapter. A random forest takes the query, one retrieved case and their difference, and
  predicts how that case's answer should be corrected; the 10 highest-attention cases are corrected and combined.
- **CB-CDH**: Heuzi's case-based case-difference heuristic (a second NN-kNN that adapts cases from stored case pairs).
- **Error**: 1 - accuracy for classification, RMSE of the standardised target for regression. Lower is better.
- **GMR**: geometric mean over tasks of the error ratio A/B. Below 1 means A (the first-named method) is better.
- **W/T/L**: tasks where A wins / ties / loses, on the 3-seed mean.
- **Holm p**: Wilcoxon signed-rank p-value, Holm-adjusted within the family of comparisons of that study.
- **Zebra**: the two small Zebra tasks (22 and 44 test rows), where one wrong answer moves the error a lot.
- 29 tasks: 14 classification and 15 regression; 20 "legacy" tasks used during development and 9 TabArena transfer tasks.

# Progress

- **Gated adaptation.** Three gates that skip pair-RF corrections likely to hurt were tested. None beats the ungated adapter.
- **NN-kNN variants.** Five untuned add-ons to the masked model were tested. Only the 4-member ensemble shows a small, non-significant gain; case sampling hurts.
- **The audit and its probe.** A mathematics audit of the core (2026-12-03) found four failure modes. We measured how often they occur in the recorded models: the masked model suffers from them, the all-case model mostly does not, except for negative feature weights and collapsed neighbours.
- **Case-based CDH under our protocol.** Heuzi's case-based adapter was run on our 29 tasks. It beats retrieval only but is not better than pair-RF.
- **All-case retraining with the audit's fixes.** The fixes remove negative weights and collapsed neighbours completely. Without re-selecting the temperature they cost a little accuracy; with it (acft) the model ties the control.
- **Adding cases without retraining.** Inserting new cases helps a little but not significantly; it does not replace retraining. The earlier removal control was corrected.
- **Zebra diagnosis.** The all-case core fails to train on Zebra in 2 of 3 seeds; on zebra_special the masked core fails too.
- **Retain on the all-case core.** Under compression the all-case core degrades less than the masked core, but bias-based retention is not better than random there.
- **Timing and explanation size.** Retrieval takes under 1 ms per query; pair-RF adds 5-6 ms for a single query. Explanation size varies from about 7 cases (digits) to about 1,300 (abalone).
- **pair-RF on the audit-fixed core.** pair-RF gives the same gain on acft as on ac; acft + pair-RF ties ac + pair-RF.
- **Small checks.** Main-table ranks with the new columns, duplicate rows, a worked explanation, retain tie rule, k-center, and the October study on fixed-split tasks.
- **Per-dataset causes.** No declared hypothesis about why NN-kNN wins or loses on a task survives Holm correction.
- **Explanation evaluation.** The final prediction (retrieval + pair-RF) can be truncated to its top 10 cases at no cost, and removing its named cases changes the prediction more than removing other cases, also against the nearest cases by learned distance.
- **Preprocessing in front of NN-kNN.** CatBoost-style and TabM-style input encodings do not improve NN-kNN + pair-RF. Two arms are still incomplete.
- **Validity checks.** Fold accounting shows that a selection-clean confirmation is impossible on our 29 tasks; tuning budgets are now tabulated; the two pair-RF gain numbers (0.811 and 0.786) are explained.

# Experiments

## 1. Gated adaptation

**Conclusion: no gate improves on the ungated pair-RF adapter.**

| variant | vs ungated, 29 tasks: W/T/L, GMR, Holm p | vs retrieval only, 29 tasks | vs retrieval only, without Zebra (27) | regression: wrong-direction corrections / all queries |
|---|---|---|---|---|
| ungated pair-RF | - | 16/4/9, 0.809, 0.055 | 14/4/9, 0.937, 0.166 | 0.319 |
| query gate | 10/8/11, 1.009, 1.000 | 16/5/8, 0.817, 0.055 | 14/5/8, 0.933, 0.166 | 0.191 |
| pair gate | 9/6/14, 1.025, 1.000 | 16/5/8, 0.830, 0.055 | 14/5/8, 0.944, 0.166 | 0.242 |
| agree gate | 9/9/11, 1.012, 1.000 | 15/4/10, 0.819, 0.055 | 13/4/10, 0.936, 0.166 | 0.289 |
| oracle, per query (uses test targets) | 22/6/1, 0.928, not tested | 24/4/1, 0.751 | 22/4/1, 0.864 | 0.000 |
| oracle, per pair (uses test targets) | 23/6/0, 0.816, not tested | 25/4/0, 0.660 | 23/4/0, 0.756 | 0.000 |

Rows: ways to decide which corrections are applied, on the recorded all-case core's retrieval. Columns: comparisons
on the 29 tasks, seeds 50-52; last column: share of regression queries whose correction points the wrong way.

The gates do remove harmful corrections (the query gate cuts wrong-direction regression corrections from 31.9% to
19.1% of queries), but they also remove helpful ones, so the error is unchanged. The oracle rows show there is room
(GMR 0.816 against ungated), but they use the test targets and only bound what a gate could reach. For the paper,
gating is a negative result; the ungated adapter stays the default.

## 2. NN-kNN variants

**Conclusion: none of the five add-ons is worth adopting; candidate sampling hurts.**

| variant (each vs plain masked NN-kNN) | all tasks: W/T/L, GMR, Holm p | classification | regression |
|---|---|---|---|
| emb: piecewise-linear embeddings of numeric inputs, 8 bins | 11/3/14, 1.129, 1.000 (28 tasks) | 2/3/8, 1.331, 0.191 | 9/0/6, 0.979, 0.917 |
| ens: ensemble of 4 members | 17/3/9, 0.960, 0.288 | 7/3/4, 0.953, 0.456 | 10/0/5, 0.967, 0.917 |
| samp: train on 30% sampled candidate cases | 7/0/22, 1.091, 0.035 | 1/0/13, 1.184, 0.043 | 6/0/9, 1.011, 0.917 |
| ts: target statistics for categorical columns (11 tasks) | 6/0/5, 1.060, 1.000 | 3/0/4, 1.107, 1.000 | 3/0/1, 0.983, 0.625 |
| plus: all of the above | 15/2/12, 1.002, 1.000 | 5/2/7, 1.055, 1.000 | 10/0/5, 0.955, 0.917 |

Rows: variants, each the plain grid winner with one switch on, not tuned. Columns: each variant against the plain
masked model, seeds 50-52.

The ensemble is the only mild gain (17/3/9, GMR 0.960, not significant). Sampling candidates is significantly worse.
Embeddings hurt classification and help regression slightly. Caveats: all variants were untuned, they were run on the
masked model (not the all-case model of the paper), and the target-statistics variant has a train/test mismatch that
can only lower its result, so its null is inconclusive.

## 3. The audit and its probe

**Conclusion: the audit's failure modes are frequent in the masked model; the all-case model avoids the gradient
problems but has negative feature weights and collapsed neighbours.**

The mathematics audit of the NN-kNN core (2026-12-03) made several decisions; among them: retire Entmax15 and use
softmax; let every case vote (no top-K mask during training); make the per-case feature weights positive (softmax
mixing, softplus patterns); exclude a query's own case by its ID in leave-one-out. It also replaces the floored class
loss with a log-space NLL (the acl arm of point 5) and adds a centred case-bias penalty, a regression locality loss in
target units, a regression target shape fix and an adapter-only training mode. The probe measured four failure modes
(M1-M4) on the recorded models, without training.

| measure (test stream unless noted) | masked F | masked core | all-case F | all-case core |
|---|---|---|---|---|
| classification queries whose true class gets zero probability (top-K mask) | 3.13% | 3.02% | none (mask off) | none (mask off) |
| share of training loss held by queries at the probability floor | 73.68% | 75.08% | 0.00% | 0.00% |
| negative feature-weight entries, classification / regression | 21.32% / 17.42% | 12.84% / 14.25% | 22.97% / 20.49% | 22.16% / 17.81% |
| queries whose top case is a collapsed (zero-distance, non-duplicate) neighbour, cls / reg | 9.82% / 3.39% | 9.55% / 1.67% | 1.43% / 16.98% | 1.38% / 12.42% |
| stored cases never reached by any training query, cls / reg | 60.70% / 40.92% | 55.19% / 33.08% | 0.00% / 0.01% | 0.00% / 0.01% |

Rows: failure modes. Columns: the four recorded model types of the all-case handoff study, 29 tasks, seeds 50-52.

In the masked model about 3% of training queries have zero probability for their true class; they get no useful
gradient and hold about three quarters of the training loss. In classification more than half of the stored cases
(and in regression a third to two fifths) are never reached, so their bias is never trained. The all-case model removes both problems. It keeps the weight problems:
about one fifth of feature weights are negative, and in regression 12-17% of test queries take their top case at a
distance clipped to zero. This is what the fix arms of point 5 remove.

## 4. Case-based CDH under our protocol

**Conclusion: CB-CDH beats retrieval only on most tasks (18/3/8) but not significantly, and it is not better than pair-RF.**

| CB-CDH (calibrated) vs | all 29: W/T/L, GMR, Holm p | classification (14) | regression (15) | without Zebra (27) |
|---|---|---|---|---|
| retrieval only | 18/3/8, 0.829, 0.070 | 10/1/3, 0.711, 0.198 | 8/2/5, 0.957, 0.428 | 16/3/8, 0.936, 0.204 |
| pair-RF | 12/1/16, 1.025, 1.000 | 6/1/7, 1.027, 0.917 | 6/0/9, 1.023, 0.718 | 12/0/15, 0.999, 1.000 |
| F with its own NN-CDH | 13/2/14, 0.877, 1.000 | 9/2/3, 0.755, 0.312 | 4/0/11, 1.008, 0.428 | 11/2/14, 0.991, 1.000 |
| direct ExtraTrees, no cases | 17/1/11, 0.874, 0.289 | 8/1/5, 0.784, 0.312 | 9/0/6, 0.967, 0.718 | 15/1/11, 0.957, 0.744 |

Rows: what CB-CDH (Heuzi's calibrated policy, mixing weight and grid chosen on validation, 10 anchor cases) is
compared with, on the recorded all-case retrieval. Columns: task scopes, seeds 50-52.

CB-CDH adapts cases with cases, which fits the CBR story better than a random forest, but in accuracy it is level with
pair-RF; without Zebra its edge over retrieval shrinks (16/3/8, GMR 0.936, Holm 0.204) but does not vanish, and
ungated pair-RF behaves the same way without Zebra (14/4/9, GMR 0.937, Holm 0.166), so Zebra does not separate the two. On the main-table retrieval its mean rank is 3.79
against 3.57 for pair-RF (each in its own 8-method rank set). For the paper, pair-RF stays the reuse stage unless the
case-based story is judged worth a small accuracy cost; that is an owner decision (see below).

## 5. All-case retraining with the audit's fixes

**Conclusion: the fixes remove the weight pathologies completely; only acft (with the temperature re-selected) keeps
the control's accuracy.**

| arm vs ac (control) | all 29: W/T/L, GMR, Holm p | classification | regression | classification NLL: W/T/L, GMR, Holm p | negative weight entries | top case collapsed (test) |
|---|---|---|---|---|---|---|
| ac (control) | - | - | - | - | 20.01% | 10.53% |
| acg: positive feature weights only | 11/2/16, 1.096, 0.090 | 6/2/6, 1.153, 0.838 | 5/0/10, 1.045, 0.121 | 3/0/11, 1.177, 0.054 | 0.00% | 0.43% |
| acl: log-space class loss only | 0/14/0, 1.000 (14 tasks) | 0/14/0, 1.000 | - | 8/0/6, 1.010, 1.000 | 22.15% | 1.35% |
| acr: clip negative weights to zero only | 9/12/8, 1.000, 0.687 | 1/10/3, 1.002, 0.930 | 8/2/5, 0.998, 0.279 | 6/1/7, 1.009, 1.000 | 0.00% (20.94% exactly zero) | 12.01% |
| acf: all fixes | 11/2/16, 1.090, 0.090 | 6/2/6, 1.141, 0.838 | 5/0/10, 1.045, 0.121 | 3/0/11, 1.178, 0.054 | 0.00% | 0.00% |
| acft: all fixes, temperature re-selected | 10/3/16, 1.024, 0.517 | 5/3/6, 1.013, 0.930 | 5/0/10, 1.034, 0.214 | 6/0/8, 1.070, 0.724 | 0.00% | 0.00% |

Rows: retraining arms on the same splits and winners as the control. Columns: test error against the control, then
classification log-loss (NLL), then two weight diagnostics pooled over all 87 units (42 classification units for acl, which is classification only).

The fixes do what the audit intended: no negative weights and no collapsed top cases. Without re-selecting the
temperature they cost accuracy on 16 of 29 tasks (GMR 1.09) and raise classification NLL (GMR 1.18). Re-selecting the
temperature on development seeds (acft) brings accuracy back to a tie (GMR 1.024, Holm 0.52), and on transfer tasks
acft is slightly better (5/0/4, GMR 0.948; on tabarena_363623 0.0646 to 0.0454). The log-space loss alone changes
nothing on any task. acft is the cleaner model to explain (point 13); whether it becomes the paper's main model is an
owner decision.

## 6. Adding cases without retraining (insertion)

**Conclusion: inserting cases helps a little, never significantly, and does not reach a retrained model.**

| study | comparison | scope | W/T/L | GMR | Holm p |
|---|---|---|---|---|---|
| cheap: validation rows inserted into recorded cores | insert (mean rule) vs recorded core | classification, 14 | 8/3/3 | 0.989 | 0.298 |
| cheap | insert (mean rule) vs recorded core | regression, 12 | 5/0/7 | 1.010 | 0.850 |
| cheap | insert (nearest rule) vs recorded core | regression, 12 | 4/0/8 | 1.119 | 0.068 |
| cheap, removal control corrected (1/3 of cases removed) | remove vs recorded core | regression, 12 | 0/0/12 | 1.073 | 0.0015 |
| clean 70/30, retrieval only | insert 30% (mean rule) vs 70% core | all, 29 | 15/3/11 | 0.987 | 0.280 |
| clean 70/30, retrieval only | insert 30% (nearest rule) vs 70% core | all, 29 | 10/3/16 | 1.125 | 0.173 |
| clean 70/30, retrieval only | 70% core vs full retrained core | all, 29 | 4/0/25 | 1.111 | 0.0027 |
| clean 70/30, retrieval only | insert 30% (mean rule) vs full retrained core | all, 29 | 6/0/23 | 1.096 | 0.0054 |
| clean 70/30, + pair-RF | insert 30% (mean rule) vs 70% core | all, 29 | 14/3/12 | 0.969 | 0.249 |
| clean 70/30, + pair-RF | insert 30% (mean rule) vs full retrained core | all, 29 | 7/1/21 | 1.040 | 0.159 |

Rows: three studies. "Cheap" adds the validation rows to the recorded cores (optimistic: those rows steered early
stopping). "Clean 70/30" trains a core on 70% of the training rows and inserts the other 30% without retraining. W/T/L
is the first-named arm against the second.

The share of the gap to a fully retrained core that insertion recovers is 0.274 in aggregate (median 0.167) with the
mean rule; the nearest-neighbour rule does harm (aggregate -1.391), because many distances are exactly zero and the new
case copies a tied set. Removing cases always hurts regression, so the case base does carry information, but adding
cases without retraining recovers only part of it. The earlier removal control removed too many cases on large tasks
(mean regression error over all 15 tasks 0.635); with a fixed share of one third it is 0.426, against 0.410 for the
intact core. For the
paper, "maintenance without retraining" is not supported.

## 7. Zebra diagnosis

**Conclusion: on Zebra the all-case core fails to train in 2 of 3 seeds; on zebra_special both cores fail.**

| task, seed | all-case core: test error | all-case: best epoch / epochs run | all-case test predictions (true) | masked core: test error |
|---|---|---|---|---|
| zebra, 50 | 0.545 | 1 / 42 | [20, 2] ([12, 10]) | 0.000 |
| zebra, 51 | 0.000 | 300 / 300 | [12, 10] ([12, 10]) | 0.000 |
| zebra, 52 | 0.455 | 26 / 67 | [22, 0] ([12, 10]) | 0.045 |
| zebra_special, 50 | 0.250 | 142 / 183 | [25, 19] ([24, 20]) | 0.250 |
| zebra_special, 51 | 0.545 | 5 / 46 | [26, 18] ([24, 20]) | 0.295 |
| zebra_special, 52 | 0.364 | 141 / 182 | [18, 26] ([24, 20]) | 0.318 |

Rows: task and seed. Columns: the recorded all-case core (its pre-adaptation error), when its best validation epoch
came, its predicted class counts on test, and the masked core's error.

On Zebra seed 50 the best epoch is the first; on seed 52 the model predicts one class for every row. On zebra_special
the masked core is about as bad, so the problem is not specific to the all-case model there. pair-RF repairs both
tasks (ac: Zebra 0.333 to 0.000, zebra_special 0.386 to 0.053), so a large part of the classification gain from
reuse is the repair of a broken core. Every pooled result in the paper should be shown with and without Zebra.

## 8. Retain on the all-case core

**Conclusion: the all-case core loses less under compression than the masked core, but bias-based retention does not
beat random selection inside it.**

| comparison (test error after a short finetune; seeds 30-32) | classification, 20% kept | classification, 50% kept | regression, 20% kept | regression, 50% kept |
|---|---|---|---|---|
| all-case vs masked core, random selection | 12/1/1, GMR 0.665 | 11/0/3, 0.715 | 13/0/2, 0.918 | 14/0/1, 0.917 (Holm < 0.05) |
| bias retention vs random, all-case core | 6/2/6, 0.981 | 6/2/6, 0.962 | 11/0/4, 0.871 | 10/0/5, 0.993 |
| EnergyCompress vs random, all-case core | 10/1/3, 0.913 | 5/3/6, 1.013 | 13/0/2, 0.845 (Holm < 0.05) | 13/0/2, 0.984 |
| bias retention vs EnergyCompress, all-case core | 2/4/8, 1.074 | 5/6/3, 0.950 | 3/0/12, 1.030 | 5/0/10, 1.009 |
| KNN-Shapley vs random, all-case core | 1/0/13, 1.297 (Holm < 0.05) | 1/2/11, 1.359 | 2/0/13, 1.355 (Holm < 0.05) | 0/0/15, 1.422 (Holm < 0.05) |

Rows: comparisons; W/T/L and GMR with the first-named method as A. Columns: memory kept and task type.

At full memory the source lists the all-case core ahead of the masked core on classification (10/1/3, GMR 0.841), but
the same line gives a higher mean error for all-case (0.1373 vs masked 0.1228), so this line is inconsistent and is
being checked. If it holds, only part of
the large gap at 20% kept is better degradation, and the numbers are after a finetune. Inside the all-case core bias
retention is level with random on classification and behind EnergyCompress on regression. The masked-study verdicts of
last week also depend on the tie rule (point 11). For the paper, retain stays a short negative finding.

## 9. Timing and explanation size

**Conclusion: retrieval is fast; pair-RF dominates the single-query cost; explanation size depends strongly on the task.**

| task | stored cases | input dimension | retrieval, one query (ms) | retrieval, batch of 256 (µs per query) | cases holding 50% / 90% of attention (median) | pair-RF added, one query (ms, seed 50) | pair-RF added, batch (µs per query, seed 50) |
|---|---|---|---|---|---|---|---|
| iris | 90 | 16 | 0.133 | 2.6 | 9.3 / 22.3 | 5.32 | 31.8 |
| yacht | 184 | 6 | 0.064 | 3.0 | 15.5 / 61.7 | 5.39 | 64.4 |
| digits | 1,077 | 64 | 0.250 | 334.6 | 2 / 7.3 | 5.41 | 64.9 |
| abalone | 2,505 | 16 | 0.472 | 142.8 | 371.7 / 1,319.7 | 5.56 | 113.6 |
| tabarena_363631 | 3,000 | 16 | 0.442 | 287.2 | 277.3 / 856 | 6.05 | 76.6 |
| tabarena_363705 | 3,000 | 81 | 0.646 | 1,245.1 | 22 / 264.3 | 6.14 | 154.4 |
| tabarena_363681 | 3,000 | 120 | 0.749 | 1,814.3 | 27 / 321 | 6.05 | 163.8 |

Rows: 7 tasks at full case base, F model, single thread. Columns: retrieval time, attention concentration,
and the extra cost of pair-RF over its 10 anchor cases.

One query costs under 1 ms of retrieval and 5-6 ms of pair-RF. In batches pair-RF costs 0.03-0.17 ms per query, less
than batched retrieval on wide tasks. Batched retrieval on the widest task (1.8 ms per query) is slower than a single
query (0.75 ms); the cause is not diagnosed, and this is something to fix or explain, not a number to quote. Explanations are compact on
digits (7.3 cases hold 90% of attention) and diffuse on abalone (1,320 cases). No comparison with the baselines'
timings has been made yet.

## 10. pair-RF on the audit-fixed core

**Conclusion: the adapter's gain does not depend on the negative weights of the control; acft + pair-RF ties ac + pair-RF.**

| comparison | all 29: W/T/L, GMR, Holm p | classification (14) | regression (15) | without Zebra (27) |
|---|---|---|---|---|
| acft + pair-RF vs ac + pair-RF | 10/5/14, 0.973, 0.484 | 5/5/4, 0.922, 1.000 | 5/0/10, 1.023, 0.333 | 9/4/14, 1.016, 0.329 |
| ac + pair-RF vs ac retrieval only | 16/4/9, 0.809, 0.092 | 7/4/3, 0.692, 0.237 | 9/0/6, 0.937, 0.416 | 14/4/9, 0.937, 0.272 |
| acft + pair-RF vs acft retrieval only | 16/3/10, 0.769, 0.139 | 7/3/4, 0.630, 0.640 | 9/0/6, 0.926, 0.362 | 14/3/10, 0.951, 0.329 |
| relative gain on acft vs on ac | 14/3/12, 0.950, 0.990 | 5/3/6, 0.911, 1.000 | 9/0/6, 0.989, 0.679 | 12/3/12, 1.015, 0.458 |

Rows: comparisons with the identical adapter recipe on both cores. Columns: task scopes, seeds 50-52.

Regression corrections point the wrong way on 43.3% of applied corrections with ac and 42.8% with acft; in
classification 36.0% and 39.9% of changed predictions are made worse. So the adapter's errors are not caused by the
collapsed neighbours of the control. Within this study's own Holm family the adapter gain over retrieval is not
significant on either core (Holm 0.092 and 0.139); point 15 explains which gain number the paper should quote.

## 11. Small checks

**Conclusion: each check is one line; together they qualify several earlier statements.**

| check | result |
|---|---|
| Main table with the new columns | F + pair-RF mean rank 3.57, behind CatBoost 2.97 (8 methods). Without Zebra 3.70, third behind CatBoost 3.04 and TabM 3.50. On the 24 TabPFN tasks 5.25, behind TabPFN 2.29; vs TabPFN 4/3/17, GMR 1.103, Holm 0.016. F + CB-CDH ranks 3.79 in its own set. |
| Duplicate rows | Test rows that duplicate a training row: car 21.8%, regression wine 22.0%, tabarena_363705 17.1% (1,206 of 1,212 with a different label). Removing them leaves every pooled verdict unchanged (pair-RF vs F retrieval GMR 0.8114 to 0.8109); 4 per-task verdicts flip. |
| Worked explanation | digits, seed 50, first query: the top case holds 0.925 of attention, with bias 2.64, at a larger distance (9.18) than the second case (9.06): bias, not similarity, decides. body_fat: the top 5 cases hold only 0.157. |
| Retain tie rule | Replacing the 0.005 tolerance with the exact tie rule changes 86 cells; e.g. EnergyCompress vs random, all-case core, classification, 20% kept: 5/7/2 becomes 10/1/3. |
| k-center | The recorded keep sets are the centres (rerun reproduces them, Jaccard 1 on all 29 tasks). The learned distance is asymmetric: max abs(D - Dᵀ) reaches 219 (tabarena_363693); using Dᵀ instead of D keeps very different cases (Jaccard as low as 0.118). |
| October study on the 14 fixed-split OpenML tasks | F vs retrieval only GMR 0.990 [0.970, 1.010]; vs CatBoost 1.120 [1.036, 1.211]; vs TabM 1.069 [1.034, 1.105]. No endpoint is supported (non-inferiority margin 0.1, still PI-pending). |

Rows: checks. Column: the result in one line.

The rank of the pair-RF model depends on Zebra, and TabPFN is significantly better where it ran. Duplicates do not
change any pooled conclusion. The explanation example shows that the per-case bias, not distance, can decide which
case is named, which an interpretability reviewer will ask about (measured over all tasks in point 13). The October
non-inferiority tests against CatBoost and TabM fail on the clean-split subset as well.

## 12. Per-dataset causes

**Conclusion: no declared cause survives Holm correction; the two strongest hints are weight disagreement with RF and
interaction-heavy tasks; "loses where most columns are categorical" is not supported.**

| hypothesis (declared before reading the outputs) | outcome | tasks in / out | W/T/L in | p | Holm p | verdict |
|---|---|---|---|---|---|---|
| H11: loses to RF where learned weights rank features unlike RF (rho < 0.3) | gap to RF | 7 / 22 | 2/0/5 | 0.008 | 0.092 | direction only |
| H8: pair-RF helps more where RF clearly beats linear (ratio < 0.7) | adapter gain | 12 / 17 | 9/0/3 | 0.022 | 0.247 | direction only |
| H1: loses to CatBoost where most columns are categorical / one-hot | gap to CatBoost | 10 / 19 | 3/1/6 | 0.909 | 1.000 | not supported |
| H2: loses to CatBoost with a categorical column of >= 10 levels | gap to CatBoost | 5 / 10 | 1/0/4 | 0.679 | 1.000 | direction only |
| H3: loses on capped tasks (3,000 stored cases) | gap to CatBoost | 5 / 24 | 1/0/4 | 0.845 | 1.000 | direction only |
| H5: loses to RF where 1-NN leave-one-out disagreement >= 0.2 (label noise) | gap to RF | 7 / 7 | 4/0/3 | 0.456 | 1.000 | direction only |
| H9: loses where >= 5% of queries have a collapsed top case | gap to CatBoost | 9 / 20 | 4/0/5 | 0.832 | 1.000 | direction only |
| H10: loses where training rows / dimension < 20 | gap to CatBoost | 10 / 19 | 3/1/6 | 0.731 | 1.000 | direction only |
| H4, H3b, H6, H7 (small smooth regression; capped vs TabM; heavy tails; concentrated relevance) | various | - | - | >= 0.233 | 1.000 | direction only or not supported |

Rows: declared hypotheses about the paper model (ac + pair-RF), 29 tasks. Columns: the outcome tested, task counts
inside and outside the predicate, W/T/L of NN-kNN inside it, Mann-Whitney p and Holm p over all 12 hypotheses (H1, H2, H3, H3b, H4-H11).

The paper model's own standing: mean rank 3.83 (CatBoost 2.91), vs CatBoost 10/1/18, GMR 0.960, Holm 0.385; its
retrieval alone loses significantly to CatBoost (7/0/22, GMR 1.186, Holm 0.021). The categorical explanation for the
losses to CatBoost is not supported, which matters for point 14. With 14-15 tasks per type these analyses can only
suggest causes; the per-task grouping is an interpretation, not a finding.

## 13. Explanation evaluation

**Conclusion: the top 10 cases are enough for the final prediction, removing the named cases changes the prediction more than removing other cases, even against
the nearest cases by learned distance, and acft gives a cleaner distance; but which cases are named depends on the core.**

| measure (final prediction = retrieval + pair-RF unless noted) | ac | acft |
|---|---|---|
| attention mass of the 10 anchor cases (mean) | 0.475 | 0.575 |
| cases holding 90% of attention (median over units) | 97.3 | 53.0 |
| keep only top 10 cases vs all cases: GMR (W/T/L), 29 tasks | 0.999 (6/12/11) | 1.002 (5/13/11) |
| keep only top 5 cases vs all cases | 1.031 (5/6/18), Holm < 0.05 | 1.012 (4/7/18) |
| retrieval only, keep top 10 vs all | 1.216 (5/2/22), Holm < 0.05 | 1.151 (4/4/21), Holm < 0.05 |
| delete top 5 vs 5 random cases: W/T/L, mean d | 25/4/0, 0.070 | 26/3/0, 0.082 |
| delete top 5 vs 5 nearest cases by learned distance | 19/10/0, 0.021 | 22/7/0, 0.034 |
| tasks where acft has fewer negative weights / smaller asymmetry / fewer triangle violations than ac (of 29) | - | 25 / 29 / 26 |
| top-1 case overlap between ac and acft, same seed (Jaccard, per task) | 0.038 (tabarena_363675) to 0.671 (regression wine) | same |

Rows: measures on 29 tasks, seeds 50-52, nothing retrained. "d" is the change in the prediction when the top cases are
deleted minus the change when the comparison cases are deleted (positive: the named cases matter more); all deletion
rows have Holm p below 0.001.

Truncation answers last week's worry that all-case explanations are too large: with pair-RF on top, the 10 anchor
cases give the same error as all cases; retrieval alone does need many cases on regression. Deleting the named cases
changes the final prediction more than deleting the nearest cases by the model's own distance, on every task that is
not a tie. The bias often decides attention (e.g. abalone: the top case is not the nearest one for 99.8% of queries,
median distance rank 766), and the two cores name largely different cases (top-1 overlap 0.041 on tabarena_363702,
0.060 on tabarena_363623), so explanations are not stable across retrains. With acft the distance has no negative
weights, is nearly symmetric and violates the triangle inequality on fewer triples (yacht: 15.4% with ac, 0.0% with acft).

## 14. Preprocessing in front of NN-kNN

**Conclusion: no input encoding improves NN-kNN + pair-RF. The fixed arms are complete; the two temperature arms are
still missing 18 units, so their rows are partial.**

| arm (numeric / categorical inputs) | tasks | retrieval only vs ac: W/T/L, GMR, Holm p | + pair-RF vs ac + pair-RF | mean rank of arm + pair-RF (own 8-method set) |
|---|---|---|---|---|
| ac control (standardised / one-hot) | 29 | - | - | 3.83 |
| q: quantile transform / one-hot | 28 | 15/2/11, 1.003, 1.000 | 13/2/13, 1.000, 1.000 | 3.79 |
| ple: quantile + piecewise-linear encoding / one-hot | 28 | 15/1/12, 0.917, 1.000 | 8/1/19, 1.077, 1.000 | 3.86 |
| plet: as ple with target-aware bins / one-hot | 28 | 18/2/8, 0.890, 0.054 | 9/0/19, 1.043, 0.751 | 3.98 |
| cb: standardised / CatBoost-style target statistics | 10 | 6/0/4, 1.051, 1.000 | 4/0/6, 1.038, 1.000 | 3.98 |
| cbq: quantile / CatBoost-style target statistics | 9 | 3/0/6, 1.090, 1.000 | 1/1/7, 1.118, 0.055 | 4.22 |
| q_tau: q with temperature re-selected (PARTIAL) | 28 / 25 | 16/2/10, 0.959, 1.000 | 14/2/9, 0.996, 1.000 | 3.75 (26 tasks) |
| ple_tau: ple with temperature re-selected (PARTIAL) | 27 / 25 | 16/0/11, 0.924, 1.000 | 7/0/18, 1.118, 0.310 | 4.13 (26 tasks) |

Rows: input encodings in front of the unchanged all-case core, retrained per arm; ac is the recorded control. Columns:
tasks where the arm applies (retrieval / + pair-RF), comparisons with the control, and the arm's rank against the
recorded baselines (CatBoost ranks 2.91 in the control's set).

Target-aware piecewise-linear bins help retrieval alone (18/2/8, GMR 0.890, Holm 0.054; on the 18 numeric-only tasks
13/1/4, GMR 0.842), but the gain disappears once pair-RF is added (9/0/19). The CatBoost-style categorical encodings
do not help, consistent with point 12. So for the paper the gap to CatBoost is not explained by our input encoding.
Caveats: the tau arms miss 18 units on 4 regression tasks and must be re-summarised; on one task the cb encoder was
recorded as identity, and 2 inert cb/cbq units were excluded; no arm may be adopted from these evaluation seeds
(declared before launch).

## 15. Validity checks

**Conclusion: a selection-clean confirmation needs new tasks; the tuning budgets are equal in candidates but not in
epochs; the paper should quote the same-core adapter gain, after one open discrepancy is explained.**

| check | finding |
|---|---|
| Fold accounting | Seeds 50-52 select the same TabArena outer splits as development seeds 20-22. On 4 legacy TabArena tasks all three evaluation folds were scored on test before (October tuning), on tabarena_363705 one. 9 TabArena splits were never scored on test (seeds 26-29, 35-39). |
| Selection exposure | On the 16 random-holdout tasks about 36% of the test rows of any later seed were validation rows used for selection on seeds 20-21; on TabArena 0.167 / 0.167 / 0.375 for seeds 50 / 51 / 52, and 0.306 on every task for unused (fresh) seeds; over all 29 tasks fresh seeds expose 31%-36% (0.306 TabArena, 0.360 random holdout). No new seed on the 29 tasks is selection-clean. |
| Tuning budget | Every main method and the NN-kNN cores searched 32 candidates on seeds 20-21 (64 screens, 6 refits). Epochs differ: the all-case NN-kNN grid screened at 150/30 and refitted at 600/60 (max epochs / patience), the baselines at 60/15 and 300/40. F also had the October greedy tuning (89 conditions, seeds 20-25). TabPFN is untuned. pair-RF picks 1 of 4 settings per evaluation seed on inner validation rows. |
| 0.811 vs 0.786 | Both are pair-RF vs "retrieval only", 17/4/8. 0.811 (raw p 0.0068) compares against F's own retrieval, the same core the adapter was fitted on: this is the adapter's gain. 0.786 (raw p 0.0043, last week) compares against a separately trained retrieval-only model and mixes in the difference between two cores. The two baselines agree in 32 of 87 cells. |
| Open discrepancy | F's rebuilt retrieval equals the F unit's own recorded pre-adaptation error in only 13 of 87 cells. This must be explained before 0.811 is quoted for F. For the current paper model (ac + pair-RF) the same-core number is 16/4/9, GMR 0.809, raw p 0.0230. |

Rows: the three checks (no training). Column: what the configs and recorded summaries show.

The clean confirmation planned last week cannot be done with fresh seeds on these 29 tasks: it needs tasks never used
in development, with the recipe frozen first. The budget table answers a reviewer's question about fairness; the
epoch difference and F's extra October tuning favour NN-kNN and must be stated. Last week's "GMR 0.786" overstates the
adapter's own gain; the Holm family for the paper's adapter claim still has to be declared.

# IJCAI-27 readiness

An area-chair style assessment and a second reviewer were run on 2026-12-08 (read-only).

- **Overall judgement.** About 30-35% ready (experiments about 50%, statistical validity about 20%, writing about 5%).
  The second reviewer agrees on about 30% and puts writing closer to 0%, because the draft must be written by the
  authors themselves. Nothing is yet a positive result at the bar of a clean test.
- **Framing.** The assessment recommends "learned all-case retrieval as an interpretable predictor", with revise and
  retain moved to a short negative-findings section. The second reviewer finds parity with CatBoost/TabM not supported
  and proposes "learned retrieval with case-difference reuse: what each CBR stage adds", dropping "full-cycle". Its main
  positive claim is that reuse beats retrieval only and a case-free forest on the same retrieval.

| rank | gap (assessment, with the second reviewer's additions) | addressed by the overnight work? |
|---|---|---|
| 1 | No clean confirmation | Partly: validity checks show it needs fresh tasks; protocol not yet written |
| 2 | Preprocessing parity of baselines (CatBoost without categorical features, TabM without its embeddings) | Running: native-input CatBoost, TabM, ModernNCA; and the NN-kNN encodings of point 14 |
| 3 | Parity claimed without a margin; TabPFN significantly better and run on 24 of 29 tasks | No |
| 4 | Reuse gain partly from Zebra and a failing core | Analysed (points 7, 10); reporting with and without Zebra is zero-cost |
| 5 | Explanations large on regression; final prediction not explained | Done (point 13) |
| 6 | Revise and retain give no positive result | Point 8 again shows no positive result (exploratory); to be one paragraph |
| 7 | Related work and positioning, including novelty against the co-authors' IJCAI-25/26 NN-kNN papers and the case-difference literature (the second reviewer's top risk) | No (desk work) |
| 8 | Paper artefacts (figures, tables) | No |
| + | Tuning-budget table | Done (point 15) |
| + | Ablation of per-case bias and per-case weights | Running (per-case ablation, r760) |
| + | Scalability beyond 3,000 training rows; TabR baseline | No |

# Running now

Status as of 2026-12-08 05:59 MST (12:59 UTC).

| experiment | host | done / total | state |
|---|---|---|---|
| Preprocessing, temperature arms (q_tau, ple_tau) | r760 | training 56/56 exit 0; adapter jobs of all arms 480 exit 0 (483 expected) | summary still lists 18 missing tau-arm units; to be re-summarised |
| Per-case ablation, phase 1 (training of 4 arms x 29 tasks) | r760 | 19/116 | 13 jobs running, 97 not finished |
| Per-case ablation, phase 2 (pair-RF on each arm) | r760 | 0/348 | waits for phase 1 |
| Native-input baselines: catboost_native | xps8960 | 27 exit 0 (declaration: 29 tasks; the job list holds 28 plus a smoke test) | 1 running |
| Native-input baselines: tabm_native | xps8960 | 28/29 | 1 running |
| Native-input baselines: modernnca_q | xps8960 | 25/28 | 3 running |
| Explanation evaluation | r760 | 29/29 tasks | finished (one job rerun by hand) |

# Open owner decisions

- **Main model: ac or acft.** acft ties ac in accuracy (point 5), with or without pair-RF (point 10), and gives a
  cleaner, nearly symmetric distance without negative weights (point 13). The main table so far uses F and F + pair-RF (handoff
  F retrieval cores), not ac; ac + pair-RF is the paper model only in the per-task analysis, preprocessing and
  fix_pairrf studies.
- **Reuse stage: pair-RF or CB-CDH.** pair-RF is slightly better (rank 3.57 vs 3.79) but is a random forest; CB-CDH is
  case-based; without Zebra neither it (16/3/8, Holm 0.204) nor ungated pair-RF (14/4/9, Holm 0.166) is significantly
  better than retrieval (point 4).
- **Venue and framing: IJCAI-27 or ICCBR.** ICCBR is the venue the PI and co-authors named; the novelty risk against
  our own earlier NN-kNN papers is high for an IJCAI main track. The framing (see readiness) also needs PI sign-off.
- **Push of the 33 unpushed commits** of the neural-cbr branch.
- **Where xps8960 results should live**: its system disk is 94% full (106 GB free) and the native-baseline units are
  written there.
- **The other author's uncommitted audit files** (about 38 files in the neural-cbr worktree): when and by whom they
  are committed. We have not touched them.
- **Syncing Heuzi's newer core** (upstream commit 57d65c6) into our branch.
- **Leftover scratch on r760**: about 3.4 GB under `/var/tmp`, 17 GB in `NN-KNN/scratch/var-tmp-20261201` and the
  `scratch/jobtmp/pymp-*` directories; nothing was deleted.

# TODO

Running now:

- Preprocessing temperature arms: finish the 18 missing units and re-summarise (point 14 then becomes complete).
- Per-case ablation: phase 1 (19/116), then phase 2 (pair-RF, 348 jobs), then the summary.
- Native-input CatBoost, TabM and ModernNCA: 5 jobs left on xps8960; then collect the units and build the side-by-side table.

Planned:

- Explain why F's rebuilt retrieval matches its recorded pre-adaptation error in only 13 of 87 cells, then declare the
  Holm family for the paper's adapter claim.
- Write and freeze the clean-confirmation protocol on TabArena/TALENT tasks never used in development (frozen recipe,
  equal tuning budget for every method), before any further result is read.
- TabPFN v2 on the 5 missing tasks; a TabR baseline.
- One or two tasks with 10,000-50,000 training rows, or a stated scope limit.
- Report every pooled table with and without Zebra; fix or explain the slow batched retrieval on wide tasks.
- Related work and positioning (case-difference adaptation literature, our own NN-kNN papers, TabR/ModernNCA).
