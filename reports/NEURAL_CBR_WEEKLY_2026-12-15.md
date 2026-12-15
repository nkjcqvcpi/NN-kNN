# Neural CBR (NN-kNN) weekly report, 2026-12-15

Covers Monday 2026-12-07 to Tuesday 2026-12-15.

**Every result in this report is exploratory.** Each experiment uses 3 seeds, the settings were chosen by us, and
nothing here is a confirmed result.

Terms used throughout:

- **NN-kNN**: a neural network that predicts from stored training cases. Each case gets an attention weight from a
  score (a per-case bias minus a learned distance), and the prediction is the attention-weighted vote of the case labels.
- **ac**: the all-case NN-kNN core, where every stored case votes. **acft**: ac retrained with the fixes of the
  2026-12-03 mathematics audit and its temperature re-selected.
- **Temperature** \( \tau \): the divisor of the scores inside the softmax; a larger \( \tau \) spreads attention over more cases.
- **pair-RF**: the reuse (adaptation) stage. A random forest takes the query, one retrieved case and their difference,
  and predicts how that case's answer should be corrected; the 10 highest-attention cases are corrected and combined.
- **Retrieval only**: the core's prediction without pair-RF.
- **Baselines**: TabPFN v2 (a pretrained tabular transformer, no tuning), CatBoost (gradient-boosted trees), TabM (an
  MLP with shared-weight ensemble heads), ModernNCA (a neural nearest-neighbour model with a learned embedding).
- **Error**: 1 − accuracy for classification; RMSE of the train-standardised target for regression. Lower is better.
- **GMR**: geometric mean over tasks of the error ratio A/B. Below 1 means A (the first-named method) is better.
- **W/T/L**: tasks that A wins / ties / loses against B, on the mean over seeds.
- **Holm p**: Wilcoxon signed-rank p-value over tasks, Holm-adjusted within the family of comparisons of that study.
- **Tasks**: 29 tasks, 14 classification and 15 regression. 9 TabArena tasks carry a 3,000-row cap on the training set.
- **Development seeds** 20/21: used to design and select. **Evaluation seeds** 50–52: test rows, used for the final
  comparison. In the "SOTA gap" study (points 4–11), 16 of the 29 tasks (the development tasks) informed the design.

# Progress

1. Finished three checks of the ac core (12-07/08): pair-RF on the audit-fixed core acft, a per-case ablation of the
   core, and input encodings with a re-selected temperature. Also finished the explanation evaluation.
2. Re-ran CatBoost, TabM and ModernNCA with their own (native) input handling and compared NN-kNN + pair-RF with them
   (12-08).
3. Ran phase 3 of the audit ablation (12-09/10): a fair re-test of the decisions of the 2026-12-03 mathematics audit,
   where each arm re-selects its own temperature, top-K or penalty coefficients and gets a larger training budget.
4. Ran diagnostic probes of the gap between NN-kNN + pair-RF and TabPFN v2 on development seeds (12-13).
5. Diagnosed the gap to ModernNCA: found that the earlier ModernNCA reference was selected on the rows it was scored on,
   and built a wide core aligned with ModernNCA (wide2) to compare under one protocol.
6. Built a new retrieval core, **be**: a shared-weight ensemble of 8 or 16 members of the wide2 core; the prediction is
   the mean over members of attention × case labels. Measured which components of the wide cores carry the gain.
7. Measured the reuse-stage (pair-RF) gain on each core.
8. Tested routes to close the gap to TabPFN v2: TabPFN fitted on the cases retrieved by be, a mix of the two, and
   averaging the best configurations.
9. Tested a jointly trained per-case adaptation term (bea).
10. Ran the final comparison on evaluation seeds and test rows: be with selection by validation rank and top-5
    averaging (be_eval_top5) against TabPFN v2, CatBoost, TabM, ModernNCA and our earlier models.
11. Gave CatBoost, TabM and ModernNCA the same selection and top-5 treatment as be, and measured what that treatment
    gives them.
12. Wrote the project document (introduction, related work, approach, evaluation framework, analysis). No experiment.

# Experiments

## 1. Checks of the ac core (12-07/08)

| comparison | retrieval only: W/T/L, GMR, Holm p | + pair-RF: W/T/L, GMR, Holm p |
|---|---|---|
| acft vs ac (same adapter recipe on both) | - | 10/5/14, 0.973, 0.484 |
| ablation: no per-case bias vs ac | 9/3/17, 0.9738, 1.0000 | 17/6/6, 0.9570, 0.1919 |
| ablation: shared feature weights instead of per-case weights vs ac | 14/1/14, 1.0100, 1.0000 | 13/1/15, 1.0243, 1.0000 |
| ablation: both removed (soft kNN with a learned metric) vs ac | 11/0/18, 1.0267, 0.9435 | 12/1/16, 1.0115, 1.0000 |
| ablation: plain soft kNN on raw inputs (nothing learned) vs ac | 1/0/28, 1.9982, 0.0000 | 9/1/19, 1.0502, 0.4350 |
| encoding q_tau (quantile inputs, temperature re-selected) vs ac | 16/2/10, 0.9593, 1.0000 | 15/2/11, 0.9991, 1.0000 |
| encoding ple_tau (quantile + piecewise-linear inputs, temperature re-selected) vs ac | 17/0/11, 0.9238, 1.0000 | 8/0/20, 1.1077, 0.1683 |

Rows: the comparisons, each arm (A) against the ac control (B), 29 tasks (28 for the encodings), evaluation seeds
50–52. Columns: the result with retrieval only and with pair-RF on top.

Reading. pair-RF gives the same result on the audit-fixed core as on ac, so the adapter's gain does not depend on the
negative weights the audit removed. In retrieval only, the learned distance clearly matters: a soft kNN with nothing
learned is about twice as bad. A benefit of the per-case bias or of the per-case feature weights is not detectable over
the 29 tasks, and with pair-RF on top even the plain soft kNN is not detectably worse. This weakens the claim that
per-case parameters are the source of accuracy. No input encoding improves NN-kNN + pair-RF, also after re-selecting the
temperature. The explanation evaluation showed that the final prediction can be cut to its top 10 cases at no cost (GMR
0.999, 6/12/11), and that deleting the top 5 named cases changes the prediction more than deleting 5 random cases
(25/4/0) or the 5 nearest cases by learned distance (19/10/0).

## 2. Baselines with native input handling (12-08)

| comparison | W/T/L | GMR | Holm p |
|---|---|---|---|
| CatBoost (native) vs CatBoost (our one-hot inputs) | 8/11/10 | 1.0151 | 0.9421 |
| TabM (native) vs TabM (our inputs) | 19/1/9 | 0.7621 | 0.0345 |
| ModernNCA (quantile inputs) vs ModernNCA (our inputs) | 15/2/12 | 0.8550 | 0.9421 |
| NN-kNN + pair-RF vs CatBoost (native) | 10/1/18 | 0.9182 | 0.5929 |
| NN-kNN + pair-RF vs TabM (native) | 10/0/19 | 1.0421 | 0.5929 |
| NN-kNN + pair-RF vs ModernNCA (quantile) | 10/2/17 | 1.0546 | 0.5929 |

Rows: comparisons over 29 tasks, evaluation seeds 50–52. Columns: W/T/L, GMR and Holm p of A against B.

Reading. Only TabM improves detectably with its own inputs, and this depends on the two tiny Zebra tasks (without them,
Holm 0.1018). In mean rank NN-kNN + pair-RF falls from 3.57 (second of 8) to 3.93 (fourth of 8) against the native
baselines. Pairwise it shows no detectable difference against any of the three, but it loses on more tasks than it
wins against native CatBoost and TabM, so this is not parity.

## 3. Audit ablation, phase 3: fair re-test of the audit decisions (12-09/10)

| arm (A) vs control (B) | what A changes | retrieval only: W/T/L, GMR, Holm p | + pair-RF: W/T/L, GMR, Holm p |
|---|---|---|---|
| entx vs ac (phase 1, for reference) | Entmax15 instead of softmax, ac's temperature | 5/1/23, 1.157, 0.007 | 9/1/19, 1.063, 0.186 |
| entx_t vs ac | Entmax15, temperature re-selected (×0.5 to ×4) | 13/0/16, 0.969, 1.000 | 19/1/9, 0.985, 0.494 |
| entx_tw vs ac | Entmax15, temperature re-selected on a wider grid (×2 to ×32) | 16/0/13, 0.998, 1.000 | 11/3/15, 0.987, 0.927 |
| msk vs ac (phase 1, for reference) | top-K mask before attention, ac's temperature | 5/3/21, 1.167, 0.010 | 14/1/14, 1.112, 0.554 |
| msk_t vs ac | top-K mask, temperature and K re-selected | 8/2/19, 1.076, 0.042 | 15/2/12, 1.019, 0.494 |
| acg_t vs ac | positive feature weights, temperature re-selected | 10/3/16, 1.034, 0.316 | 13/5/11, 0.971, 0.942 |
| acg_lb vs ac_lb | positive feature weights, both with the larger budget | 9/2/18, 1.099, 0.040 | 11/3/15, 1.031, 0.942 |
| all_lb vs ac_lb | all audit decisions together, both with the larger budget | 12/1/16, 0.992, 0.891 | 15/3/11, 1.003, 1.000 |
| all_fin vs ac | all audit decisions, temperature and penalty coefficients \( \lambda \) re-selected | 15/3/11, 0.912, 0.454 | 15/5/9, 0.986, 1.000 |
| all_fin vs ac_lb | as above, against ac with the larger budget | 14/2/13, 0.927, 0.828 | 14/4/11, 0.995, 1.000 |

Rows: the arms; the two phase-1 rows show the earlier, unfair comparison. "Larger budget" is 600 epochs with patience
60. The \( \lambda \) are the coefficients of the centred case-bias penalty and of the regression locality loss; 0 is
selectable. Columns: the arm against its control over 29 tasks, evaluation seeds 50–52; all selection used development
seeds 20/21 and validation rows only. For the Entmax15 and mask rows a GMR above 1 means the audit's choice (softmax, no
mask) is better.

Reading. Phase 1 had found that Entmax15 is much worse than softmax (GMR 1.157). That was caused by the temperature:
Entmax15 needs a larger one (it picked the top of its grid, 4×, on 22 of 29 tasks), and with its own temperature it ties
softmax. The pre-attention top-K mask stays worse in retrieval only (GMR 1.076, Holm 0.042) even with K and temperature
re-selected, so dropping the mask is supported. Positive feature weights cost accuracy in retrieval only on regression
(acg_t regression 4/0/11, GMR 1.029, Holm 0.035). All audit decisions together, with their coefficients re-selected,
are not detectably different from ac (GMR 0.912 in retrieval only, Holm 0.454), and pair-RF removes most differences.
The selected case-bias coefficient was 0 on 6 of 29 tasks. So the audit's fixes make the model cleaner without changing
its accuracy.

## 4. Diagnostic probes of the gap to TabPFN v2 (development seeds)

| probe | comparison | tasks | W/T/L | GMR | decision by the pre-stated rule |
|---|---|---|---|---|---|
| starting gap | ac + pair-RF vs TabPFN v2, all | 29 | 7/3/19 | 1.0768 | defines the target |
| starting gap | ac + pair-RF vs TabPFN v2, regression | 15 | 3/0/12 | 1.1195 | - |
| starting gap | ac + pair-RF vs TabPFN v2, classification | 14 | 4/3/7 | 1.0329 | - |
| "no adapter" as a fifth pair-RF option | 5 options vs 4 | 29 | 7/18/4 | 0.9894 | keep 4 options |
| local linear correction (regression) | vs ac + pair-RF | 9 | 4/0/5 | 1.0540 | local-constant bias is not the main cause |
| do the cases matter to pair-RF? | top-10 cases replaced by random cases, error ratio | 29 | - | 3.2274 | the cases matter |
| cross-fitted pair-RF | vs in-sample pair-RF | 16 | 1/4/11 | 1.0020 | not supported |
| pair-RF on ModernNCA's retrieval | vs ModernNCA alone | 15 | 7/2/6 | 1.0078 | no gain on a strong encoder |
| TabPFN v2 fitted on the core's retrieved cases | vs TabPFN v2 on all rows | 29 | 14/3/12 | 0.9816 | a route to TabPFN exists |
| training-loop hygiene for ac | ac_hyg vs ac | 16 | 7/1/8 | 0.9580 | keep |
| leave-one-out also by distance | acd vs ac | 17 | 8/4/5 | 0.9587 | keep |

Rows: the probes. Columns: the comparison, number of tasks, W/T/L and GMR of A against B, and the decision. Probes are
chosen on one development seed's validation rows and scored on the other's, so selection and scoring rows never
coincide. Two further checks found no task near its noise floor and no link between target skew and the gap (Spearman
\( \rho = 0.186 \), p 0.508), so no target transform was added.

Reading. At the start NN-kNN + pair-RF was 7.7% behind TabPFN v2, mainly on regression (12% behind). pair-RF really uses
its cases (random cases make it about 3 times worse), but it adds nothing on top of ModernNCA's retrieval, which hinted
that its gain shrinks on a better core (point 7). Small changes to ac's training loop give about 4%. The large gap
needed a stronger core (points 5 and 6).

## 5. Gap to ModernNCA

| comparison | tasks | W/T/L | GMR |
|---|---|---|---|
| leaky ModernNCA reference vs fair ModernNCA reference | 15 | 14/0/1 | 0.8601 |
| part 1: early stopping on the scoring rows too vs not | 15 | 12/3/0 | 0.8830 |
| part 2: configuration picked on the scoring rows vs on the other seed | 15 | 10/1/4 | 0.9741 |
| wide (our first wide core) vs leaky ModernNCA | 15 | 0/0/15 | 1.1975 |
| wide vs fair ModernNCA | 15 | 7/0/8 | 1.0300 |
| wide2 in ModernNCA's configuration vs ModernNCA at the same grid point (parity arm) | 15 | 5/1/9 | 1.0033 |
| wide2 vs fair ModernNCA | 15 | 7/1/7 | 0.9832 |

Rows: comparisons on development seeds, retrieval only. "wide" is an NN-kNN core with an MLP embedding, a Euclidean
distance, a per-case bias and softmax over all cases; "wide2" is wide with every difference to ModernNCA made a switch,
ModernNCA's choice by default. The "leaky" reference was the earlier ModernNCA, whose configuration was selected and
early-stopped on the same rows it was scored on; the "fair" reference is ModernNCA re-run under our protocol.
Columns: tasks, W/T/L and GMR of A against B.

Reading. Most of the apparent gap to ModernNCA (14% by GMR) came from the leaky reference, not from the model. Under one
protocol, wide2 matches ModernNCA at the same configuration (GMR 1.0033) and is level with the fair reference (0.9832).
The wide NN-kNN core is therefore as strong as ModernNCA once the comparison is fair.

## 6. New retrieval core be and its components

| comparison | tasks | W/T/L | GMR |
|---|---|---|---|
| be vs wide2 (paired configurations) | 16 | 12/2/2 | 0.8686 |
| be vs fair ModernNCA | 15 | 13/0/2 | 0.8743 |
| wide vs ac | 16 | 11/1/4 | 0.8942 |
| factorial: periodic numeric embeddings on vs off | 16 | 8/1/7 | 0.8578 |
| factorial: width 256 vs 32 | 16 | 12/1/3 | 0.8695 |
| factorial: regularisation (weight decay and dropout) on vs off | 16 | 6/0/10 | 1.0357 |

Rows: comparisons on development seeds, retrieval only. Periodic numeric embeddings map each numeric column through
sine and cosine features before the MLP. The factorial rows compare paired configurations that differ only in one
factor. Columns: tasks, W/T/L and GMR.

Reading. The shared-weight ensemble is the largest single gain (13% over wide2), and be is 13% ahead of the fair
ModernNCA on development tasks. Within the wide core, periodic embeddings and a larger width each give about 13–14%;
regularisation gives nothing. be keeps the case-based prediction (a convex combination of stored labels), but it has no
per-case feature weights.

## 7. Reuse-stage gain by core

| core | pair-RF on the core vs the core alone: W/T/L | GMR |
|---|---|---|
| ac | 10/2/4 | 0.8967 |
| wide | 9/1/6 | 0.9286 |
| wide2 | 4/3/9 | 0.9788 |
| be | 6/2/8 | 1.0329 |
| ModernNCA (15 tasks) | 7/2/6 | 1.0078 |

Rows: the cores, from weakest to strongest. Columns: pair-RF on top of the core against the core alone, 16 development
tasks, development seeds.

Reading. The adapter's gain shrinks as the core gets stronger: about 10% on ac, 2% on wide2, and on be it hurts by 3%.
pair-RF mainly repairs errors of a weak core. This matters for the "full CBR cycle" story: with the best core, the
reuse stage as it stands does not add accuracy.

## 8. Routes to TabPFN v2

| arm (A) | vs B | tasks | W/T/L | GMR | rule | outcome |
|---|---|---|---|---|---|---|
| be | TabPFN v2 | 16 | 6/2/8 | 1.0506 | reference | - |
| TabPFN v2 fitted on the cases retrieved by be | TabPFN v2 | 16 | 6/1/9 | 1.0395 | keep if ≤ 0.98, drop if ≥ 1.02 | dropped |
| equal-weight mix of be and the above | TabPFN v2 | 16 | 8/1/7 | 1.0136 | reference | - |
| be_top5 (mean of the 5 best configurations) | be | 16 | 10/1/5 | 0.9823 | keep if ≤ 0.98 | not met |
| wide2_selAB_top5 (selection rule test) | wide2 | 16 | 12/0/4 | 0.9434 | lowest GMR among the rules, ≤ 0.97 | selAB_top5 kept |
| be_selAB_top5 | TabPFN v2 | 16 | 7/3/6 | 1.0198 | reference | - |

Rows: the arms on development seeds. selAB ranks the 32 configurations by the mean of their ranks on two validation
halves; selAB_top5 averages the predictions of the best 5 under that rank. The TabPFN rows are scored on up to 500
validation rows per split. Columns: the comparison, W/T/L, GMR, the pre-stated rule and the outcome.

Reading. No route closes the gap to TabPFN v2 on the development tasks. Fitting TabPFN on be's retrieved cases is 4%
behind full TabPFN and was dropped by its rule. Plain top-5 averaging just misses its rule for be, but the selection rule
selAB_top5, tested on wide2, passed and was carried to the evaluation seeds. With it be is 2% behind TabPFN v2 on the
development tasks.

## 9. Jointly trained per-case adaptation (bea)

bea adds a learned correction to each case: \( \hat y = \sum_i w_i \, (y_i + \delta_\theta(q, i)) \), where \( w_i \)
is the attention weight of case \( i \) and \( \delta_\theta(q, i) \) is a small network trained together with the
retrieval.

| comparison | scope | tasks | W/T/L | GMR |
|---|---|---|---|---|
| bea vs be (decision row) | all | 16 | 9/3/4 | 1.0298 |
| bea vs be | regression | 8 | 5/0/3 | 1.0719 |
| bea vs be | classification | 8 | 4/3/1 | 0.9893 |
| bea vs fair ModernNCA | all | 15 | 13/0/2 | 0.9051 |
| bea_top5 vs be_top5 (post-hoc reading) | all | 16 | 9/4/3 | 0.9815 |
| bea_top5 vs be_top5 (post-hoc reading) | regression | 8 | 6/0/2 | 0.9786 |

Rows: comparisons on development seeds. Columns: scope, tasks, W/T/L and GMR. The rule was: keep bea if GMR ≤ 0.98
against be on all 16 tasks.

Reading. bea is not kept (GMR 1.0298). It wins on more tasks than it loses, but two small regression tasks get much worse
(error ratio 1.31 on car and 1.37 on yacht), which suggests the correction overfits where there are few cases. After
top-5 averaging bea is 2% ahead of be, but this reading came after the rule and does not change the verdict.

## 10. Final comparison on evaluation seeds (test rows)

| be_eval_top5 vs | all: W/T/L, GMR | classification GMR | regression GMR | 13 tasks not used in development: W/T/L, GMR |
|---|---|---|---|---|
| TabPFN v2 | 10/2/17, 0.9973 | 0.9550 | 1.0385 | 4/2/7, 1.0023 |
| CatBoost, same treatment | 18/2/9, 0.8474 | 0.7048 | 1.0063 | 6/2/5, 0.8040 |
| TabM, same treatment | 15/3/11, 0.9902 | 0.9664 | 1.0130 | 2/3/8, 1.0286 |
| ModernNCA, same treatment (28 tasks) | 18/2/8, 0.9761 | 0.9769 | 0.9754 | 5/1/7, 1.0041 |
| ac (all-case core, retrieval only) | 26/0/3, 0.7008 | 0.5464 | 0.8841 | 10/0/3, 0.5810 |
| ac + pair-RF | 25/1/3, 0.8658 | 0.7892 | 0.9440 | 9/1/3, 0.8341 |

Rows: the baselines and our earlier models. "Same treatment" means the baseline's own 32-point grid fitted on each
evaluation seed, ranked by the same rule as be and averaged over its best 5 (point 11). TabPFN v2 has no configuration
choice and is used as is. Columns: be_eval_top5 (A) against each B over all 29 tasks, by task type, and on the 13 tasks
that did not inform the design of be.

Per-task error ratios against TabPFN v2: worst are yacht 1.44, body_fat 1.13, airfoil 1.11 and energy_efficiency 1.08
(all regression); best are zebra_special 0.40, balance 0.50, tabarena_363614 0.75 and car 0.79.

Reading. be is ahead of all baselines on classification. On regression it is level with CatBoost and TabM, about 2.5%
ahead of ModernNCA and about 4% behind TabPFN v2; the largest losses are on small regression tasks with smooth targets.
Overall it is level with TabPFN v2 and TabM and ahead of CatBoost and ModernNCA; it does not beat all baselines. On the
13 tasks not used in development it is level with TabPFN v2 and ModernNCA, ahead of CatBoost (GMR 0.8040) and behind
TabM (2/3/8, GMR 1.0286). Against
our own earlier models the step is large: 30% less error than the ac core and 13% less than ac + pair-RF. Limits: 16 of
the 29 tasks informed the design; TabPFN v2 only (no newer version); 3 seeds; the 3,000-row training cap on 9 tasks
(being removed, see TODO).

## 11. What the same treatment gives the baselines

| comparison | W/T/L | GMR |
|---|---|---|
| TabM, same treatment vs TabM (earlier tuned version) | 21/2/6 | 0.9385 |
| CatBoost, same treatment vs CatBoost (earlier tuned version) | 17/4/8 | 0.9663 |
| ModernNCA, same treatment vs ModernNCA (earlier tuned version, 28 tasks) | 18/6/4 | 0.9742 |
| be_eval_top5 vs TabM (earlier tuned version) | 18/3/8 | 0.9293 |
| be_eval_top5 vs CatBoost (earlier tuned version) | 20/1/8 | 0.8189 |
| be_eval_top5 vs ModernNCA (earlier tuned version, 28 tasks) | 21/2/5 | 0.9509 |

Rows: each baseline with the same treatment as be against its earlier tuned version (one configuration chosen on the
development seeds, a single model), and be against those earlier versions. Columns: W/T/L and GMR over 29 tasks,
evaluation seeds 50–52.

Reading. The treatment (per-seed selection plus averaging of the best 5 configurations) is worth 6% to TabM, 3% to
CatBoost and 3% to ModernNCA. Comparing be against the earlier single-model baselines would overstate its lead (for
example 0.9293 instead of 0.9902 against TabM), so the like-for-like rows of point 10 are the ones to quote.

## 12. Project document

No experiment. The document covers introduction, related work, approach, evaluation framework and analysis.

# TODO

Running now:

- The final comparison of point 10 without the 3,000-row training cap, on the 5 tasks where the cap actually removes
  rows (training sizes 6,342 to 26,970). As of 2026-12-15 13:53 UTC: TabPFN v2 and CatBoost finished; be 137/480 units,
  TabM 44/45, ModernNCA 34/303. No result has been read yet.

Planned:

- Finish and report the no-cap comparison.
- Next attempt at the regression gap on small tasks with smooth targets (yacht, body_fat, airfoil, energy_efficiency).
- Evaluate bea with top-5 averaging on the evaluation seeds, only if the PI agrees: it would deviate from the rule
  stated before the run.
- Interpretability comparison with ModernNCA (which cases each model names and how faithful they are).
- Scaling with the size of the case base.
- Original NN-kNN and plain kNN as baselines in the final comparison.
- A confirmatory study on fresh tasks that never informed the design, with the recipe frozen first.

Decisions needed from the PI:

- Venue: IJCAI-27 or ICCBR.
- Main model: be (strongest, but no per-case feature weights and no adapter) or a model that keeps those CBR parts.
- Positioning: how to present the reuse stage given that its gain vanishes on the strongest core (point 7).
